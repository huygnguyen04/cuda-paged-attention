#!/usr/bin/env python3
"""Stretch goal 3: split-K register-cap occupancy test and a work-balanced selection rule.

Part (a), occupancy test
    Every build in results/stretch/stretch_gpu_<build>_<job>.csv is one binary (default,
    cap64, and later cap56 / cap48).  For each build the paged/contiguous kernel-time ratio
    is computed from the 'layout' mode rows, which time contig, paged ordered and paged
    shuffled on the same uniform batch in the same job.  The split-K rows there use the
    default chunk (128 tokens).  The ratio is taken per job, then the median, min and max
    over jobs are reported.  The committed jobs (results/bench_gpu_*.csv) are added as the
    build "committed"; they ran the default build (the script checks that their register
    counts match).
    Registers and resident blocks per SM come from the occupancy CSVs (CUDA occupancy API,
    measured in the same job).  Spills come from results/stretch/registers_<build>.txt.

Part (b), selection rule (offline; the rule is NOT wired into the replay)
    Inputs: the batch lengths L, heads H and capacity C = blocks per SM of the split-K chunk
    kernel x SM count, for the layout and build.
      1. If len(L) * H >= C and max(L) / mean(L) < 1.2: use the optimized kernel.
      2. Else chunk = sum(L) * H / C, rounded up to a multiple of 64, clamped to 64..512,
         snapped up to a chunk that was measured in that cell.
      3. If chunk >= max(L): use the optimized kernel.  Else split-K at that chunk.
    Each cell is scored as (time of the rule's pick) / (time of the best measured variant).
    The candidates are the optimized kernel and split-K at every measured chunk; the basic
    kernel is left out (it is never the fastest).  Times are median_us, median over jobs.
    The same score is given for the optimized kernel alone and for each fixed chunk.
    Sets:
      in_sample        committed jobs, 'splitk' + 'mixed' modes (the data the rule was
                       designed on; chunks 64..512).
      in_sample_rerun  the same grid re-measured in the stretch jobs, once per build, with
                       that build's capacity.
      out_of_sample    stretch_oos_splitk / stretch_oos_mixed (default build): new batches,
                       contexts and chunks 64..2048.  This is the real test.
    Mixed-length cells are rebuilt from the trace and seed named in the CSV metadata, using
    the same draw as bench_gpu.cu (lengths_from_trace); the script checks the rebuilt
    lengths against the logged mean length and the block counts.

Outputs  results/stretch/splitk_occupancy.csv, splitk_ratio.csv (per cell),
         splitk_ratio_summary.csv (one row per build, impl and placement, with registers
         and blocks per SM), splitk_rule.csv,
         plots/stretch/fig_s3_regcap.png, plots/stretch/fig_s3_rule.png.
Caveat   The rule's form and its 1.2 threshold were chosen after seeing the in-sample data.
"""
import argparse
import glob
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H_DEFAULT = 32
CHUNK_KERNEL = "splitk_chunk"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BUILD_STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"),
               ("#ee7fac", "v"), ("#6a4ce2", "P")]
JOB_RE = r"(\d+\.\d+)"

# ---------------------------------------------------------------------------------------
# Loading


def read_meta(path):
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") and "=" in line:
                k, v = line[1:].strip().split("=", 1)
                meta.setdefault(k.strip(), v.strip())
    return meta


def load_bench(path, build, job, source):
    df = pd.read_csv(path, comment="#")
    meta = read_meta(path)
    df["build"], df["job"], df["source"] = build, job, source
    df["sms"] = int(meta.get("gpu_sms", 0))
    df["seed"] = int(meta.get("seed", 1))
    m = re.search(r"--trace\s+(\S+)", meta.get("args", ""))
    df["trace"] = m.group(1) if m else ""
    df["gpu"] = meta.get("gpu", "")
    return df


def load_occ(path, build, job):
    df = pd.read_csv(path, comment="#")
    df["build"], df["job"] = build, job
    df["sms"] = int(read_meta(path).get("gpu_sms", 0))
    return df


def load_all(res):
    st = os.path.join(res, "stretch")
    bench, occ = [], []
    for p in sorted(glob.glob(os.path.join(st, "stretch_gpu_*_*.csv"))):
        m = re.fullmatch(r"stretch_gpu_(.+)_" + JOB_RE + r"\.csv", os.path.basename(p))
        if m:
            bench.append(load_bench(p, m.group(1), m.group(2), "stretch"))
    for p in sorted(glob.glob(os.path.join(st, "stretch_occupancy_*_*.csv"))):
        m = re.fullmatch(r"stretch_occupancy_(.+)_" + JOB_RE + r"\.csv", os.path.basename(p))
        if m:
            occ.append(load_occ(p, m.group(1), m.group(2)))
    for p in sorted(glob.glob(os.path.join(res, "bench_gpu_*.csv"))):
        m = re.fullmatch(r"bench_gpu_" + JOB_RE + r"\.csv", os.path.basename(p))
        if m:
            bench.append(load_bench(p, "committed", m.group(1), "committed"))
    for p in sorted(glob.glob(os.path.join(res, "occupancy_*.csv"))):
        m = re.fullmatch(r"occupancy_" + JOB_RE + r"\.csv", os.path.basename(p))
        if m:
            occ.append(load_occ(p, "committed", m.group(1)))
    oos = []
    for kind in ("splitk", "mixed"):
        for p in sorted(glob.glob(os.path.join(st, f"stretch_oos_{kind}_*.csv"))):
            m = re.fullmatch(rf"stretch_oos_{kind}_" + JOB_RE + r"\.csv", os.path.basename(p))
            if m:
                oos.append(load_bench(p, "default", m.group(1), "oos"))
    if not bench or not occ:
        raise SystemExit("no stretch_gpu / occupancy CSVs found")
    return (pd.concat(bench, ignore_index=True), pd.concat(occ, ignore_index=True),
            pd.concat(oos, ignore_index=True) if oos else pd.DataFrame())


def spill_entries(st, build):
    """Number of ptxas lines in registers_<build>.txt with non-zero spill bytes (None if absent)."""
    p = os.path.join(st, f"registers_{build}.txt")
    if not os.path.exists(p):
        return None
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m and (int(m.group(1)) or int(m.group(2))):
                n += 1
    return n

# ---------------------------------------------------------------------------------------
# Part (a): occupancy and paged/contig ratio


def occupancy_table(occ, st):
    rows = []
    for (build, kernel, layout), g in occ.groupby(["build", "kernel", "layout"], sort=False):
        regs, bps = sorted(g.registers.unique()), sorted(g.max_blocks_per_sm.unique())
        rows.append(dict(build=build, kernel=kernel, layout=layout, jobs=g.job.nunique(),
                         registers=int(g.registers.median()), blocks_per_sm=int(g.max_blocks_per_sm.median()),
                         occupancy=float(g.occupancy.median()),
                         capacity_blocks=int(g.max_blocks_per_sm.median() * g.sms.median()),
                         same_in_all_jobs=len(regs) == 1 and len(bps) == 1,
                         nonzero_spill_entries=spill_entries(st, build)))
    return pd.DataFrame(rows)


def capacity(occtab, build, layout):
    r = occtab[(occtab.build == build) & (occtab.kernel == CHUNK_KERNEL) & (occtab.layout == layout)]
    if r.empty:
        raise SystemExit(f"no {CHUNK_KERNEL} occupancy for build {build} layout {layout}")
    return int(r.capacity_blocks.iloc[0])


def ratio_table(bench, mode="layout"):
    d = bench[(bench["mode"] == mode) & bench.impl.isin(["cuda_opt", "cuda_splitk"])]
    key = ["build", "job", "impl", "batch", "ctx", "chunk"]
    contig = d[d.layout == "contig"].set_index(key).median_us.rename("contig_us")
    rows = []
    for plc in sorted(d[d.layout == "paged"].placement.unique()):
        p = d[(d.layout == "paged") & (d.placement == plc)].set_index(key)
        j = p[["median_us", "blocks"]].join(contig, how="inner")
        j["ratio"] = j.median_us / j.contig_us
        j = j.reset_index()
        for (build, impl, batch, ctx, chunk), g in j.groupby(["build", "impl", "batch", "ctx", "chunk"]):
            rows.append(dict(build=build, impl=impl, placement=plc, batch=batch, ctx=ctx, chunk=chunk,
                             blocks=int(g.blocks.iloc[0]), jobs=len(g),
                             paged_over_contig=g.ratio.median(), min_over_jobs=g.ratio.min(),
                             max_over_jobs=g.ratio.max(),
                             contig_us=g.contig_us.median(), paged_us=g.median_us.median()))
    return pd.DataFrame(rows)


def ratio_summary(rt):
    out = []
    for (build, impl, plc), g in rt.groupby(["build", "impl", "placement"], sort=False):
        a, b = g[g.ctx == 128].paged_over_contig, g[g.ctx >= 256].paged_over_contig
        out.append(dict(build=build, impl=impl, placement=plc,
                        ctx128_min=a.min(), ctx128_max=a.max(),
                        ge256_median=b.median(), ge256_min=b.min(), ge256_max=b.max(), cells=len(g)))
    return pd.DataFrame(out)


def ratio_summary_with_occupancy(rt, occtab):
    """ratio_summary plus registers and blocks per SM of the kernel each impl launches.

    cuda_splitk is matched to the split-K chunk kernel, cuda_opt to opt_chunk.
    The ratio is over cells; each cell is the median over jobs.
    """
    s = ratio_summary(rt)
    rows = []
    for _, r in s.iterrows():
        kern = CHUNK_KERNEL if r.impl == "cuda_splitk" else "opt_chunk"
        o = occtab[(occtab.build == r.build) & (occtab.kernel == kern)].set_index("layout")
        d = dict(build=r.build, impl=r.impl, kernel=kern, placement=r.placement,
                 jobs=int(rt[rt.build == r.build].jobs.max()))
        for lay in ("contig", "paged"):
            d[f"{lay}_registers"] = int(o.registers[lay])
            d[f"{lay}_blocks_per_sm"] = int(o.blocks_per_sm[lay])
            d[f"{lay}_capacity_blocks"] = int(o.capacity_blocks[lay])
        for c in ("ctx128_min", "ctx128_max", "ge256_median", "ge256_min", "ge256_max", "cells"):
            d[c] = r[c]
        rows.append(d)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------------------
# Part (b): selection rule

M64 = (1 << 64) - 1


def mix64(x):
    x &= M64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & M64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


_traces = {}


def lengths_from_trace(repo, trace, batch, seed):
    """Same draw as lengths_from_trace() in bench/bench_gpu.cu."""
    if trace not in _traces:
        t = pd.read_csv(os.path.join(repo, trace), comment="#")
        _traces[trace] = list(zip(t.prompt_len.astype(int), t.output_len.astype(int)))
    reqs = _traces[trace]
    out = []
    for s in range(batch):
        h = mix64(seed + 0x9E3779B97F4A7C15 * (s + 1))
        p, o = reqs[(h >> 32) % len(reqs)]
        out.append(p + 1 + (h & 0xFFFFFFFF) % o)
    return out


def rule_pick(lens, heads, cap, chunks, thr=1.2):
    tot, mx = sum(lens), max(lens)
    if len(lens) * heads >= cap and mx / (tot / len(lens)) < thr:
        return ("cuda_opt", 0)
    c = min(max(64 * math.ceil(tot * heads / cap / 64), 64), 512)
    c = min([x for x in chunks if x >= c], default=max(chunks))
    return ("cuda_opt", 0) if c >= mx else ("cuda_splitk", c)


def rule_cells(df, repo, set_name, occtab, cap_build=None):
    """One row per (build, layout, mode, batch, ctx) with every variant's time and the scores."""
    d = df[df["mode"].isin(["splitk", "mixed"]) & df.impl.isin(["cuda_opt", "cuda_splitk"])]
    rows = []
    for (build, layout, mode, batch, ctx), g in d.groupby(["build", "layout", "mode", "batch", "ctx"]):
        heads = int(g.heads.iloc[0])
        njobs = g.job.nunique()
        var = {}
        for (impl, chunk), v in g.groupby(["impl", "chunk"]):
            if v.job.nunique() == njobs:  # keep variants measured in every job of the cell
                var[(impl, int(chunk))] = v.median_us.median()
        if mode == "mixed":
            seeds, traces = g.seed.unique(), g.trace.unique()
            assert len(seeds) == 1 and len(traces) == 1, "mixed cell mixes seeds or traces"
            lens = lengths_from_trace(repo, traces[0], int(batch), int(seeds[0]))
            assert int(np.mean(lens) + 0.5) == ctx, f"rebuilt mean {np.mean(lens)} != logged ctx {ctx}"
        else:
            lens = [int(ctx)] * int(batch)
        for (impl, chunk), v in g.groupby(["impl", "chunk"]):  # block-count check
            want = len(lens) * heads if impl == "cuda_opt" else heads * sum(-(-n // int(chunk)) for n in lens)
            assert (v.blocks == want).all(), f"block count mismatch {build} {layout} {mode} {batch} {impl} {chunk}"
        chunks = sorted(c for (i, c) in var if i == "cuda_splitk")
        cap = capacity(occtab, cap_build or build, layout)
        best_key = min(var, key=var.get)
        best = var[best_key]
        pick = rule_pick(lens, heads, cap, chunks)
        row = dict(set=set_name, build=build, layout=layout, lengths="mixed" if mode == "mixed" else "uniform",
                   batch=batch, ctx=ctx, max_len=max(lens), max_over_mean=round(max(lens) / np.mean(lens), 3),
                   total_tokens=sum(lens), heads=heads, capacity=cap, jobs=njobs,
                   chunks_measured="/".join(map(str, chunks)),
                   best="opt" if best_key[0] == "cuda_opt" else f"chunk{best_key[1]}", best_us=best,
                   rule_pick="opt" if pick[0] == "cuda_opt" else f"chunk{pick[1]}",
                   rule=var[pick] / best, opt=var[("cuda_opt", 0)] / best)
        for c in (64, 128, 256, 512, 1024, 2048):
            row[f"chunk{c}"] = var[("cuda_splitk", c)] / best if ("cuda_splitk", c) in var else np.nan
        rows.append(row)
    return rows


SCORE_COLS = ["rule", "opt", "chunk64", "chunk128", "chunk256", "chunk512", "chunk1024", "chunk2048"]


def rule_table(bench, oos, repo, occtab):
    rows = rule_cells(bench[bench.source == "committed"], repo, "in_sample", occtab)
    rows += rule_cells(bench[bench.source == "stretch"], repo, "in_sample_rerun", occtab)
    if not oos.empty:
        rows += rule_cells(oos, repo, "out_of_sample", occtab, cap_build="default")
    cells = pd.DataFrame(rows)
    cells.insert(0, "row", "cell")
    cells.insert(5, "cells", 1)
    summ = []
    for (s, b, lay), g in cells.groupby(["set", "build", "layout"], sort=False):
        for lens, gg in [("all", g), ("uniform", g[g.lengths == "uniform"]), ("mixed", g[g.lengths == "mixed"])]:
            if gg.empty:
                continue
            for stat, fn in (("median", np.nanmedian), ("worst", np.nanmax)):
                r = {"row": stat, "set": s, "build": b, "layout": lay, "lengths": lens, "cells": len(gg),
                     "jobs": int(gg.jobs.min())}
                for c in SCORE_COLS:
                    v = gg[c].dropna()
                    r[c] = fn(v) if len(v) else np.nan
                summ.append(r)
    return cells, pd.DataFrame(summ)

# ---------------------------------------------------------------------------------------
# Plots


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold"})


def plot_regcap(rt, occtab, path):
    style()
    builds = [b for b in rt.build.unique() if b != "committed"]
    builds = sorted(builds, key=lambda b: (b != "default", -int(re.sub(r"\D", "", b) or 999)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, impl, title in ((axes[0], "cuda_splitk", "Split-K chunk kernel (chunk 128)"),
                            (axes[1], "cuda_opt", "Optimized kernel (control)")):
        kern = CHUNK_KERNEL if impl == "cuda_splitk" else "opt_chunk"
        for i, b in enumerate(builds):
            col, mk = BUILD_STYLE[i % len(BUILD_STYLE)]
            g = rt[(rt.build == b) & (rt.impl == impl) & (rt.placement == "ordered")].sort_values("blocks")
            o = occtab[(occtab.build == b) & (occtab.kernel == kern)].set_index("layout")
            lab = (f"{b}: contig {o.registers['contig']} regs / {o.blocks_per_sm['contig']} blk/SM, "
                   f"paged {o.registers['paged']} / {o.blocks_per_sm['paged']}")
            ax.errorbar(g.blocks, g.paged_over_contig,
                        yerr=[g.paged_over_contig - g.min_over_jobs, g.max_over_jobs - g.paged_over_contig],
                        fmt=mk, color=col, ms=5, mfc="white" if i else col, mew=1.3, elinewidth=0.8,
                        capsize=0, label=lab, alpha=0.9, zorder=3 + i)
        ax.axhline(1.0, color=INK2, lw=0.8, zorder=1)
        if impl == "cuda_splitk":
            ax.axvline(1024, color=INK2, lw=0.8, ls=":", zorder=1)
            ax.text(1024, 0.45, " 1024 blocks", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("blocks launched (paged run)")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=7, loc="lower left" if impl == "cuda_splitk" else "lower right")
    axes[0].set_ylabel("paged / contiguous kernel time\n(ordered pages; median of jobs, bar = min-max)")
    fig.text(0.01, 0.005, "Layout-mode rows, uniform lengths, 32 heads, batches 1-64, contexts 128-8192. "
             "Blocks per SM from the CUDA occupancy API; 132 SMs.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_rule(cells, path):
    style()
    sets = [("in_sample", "default", "In sample (committed jobs; rule designed on these)"),
            ("out_of_sample", "default", "Out of sample (stretch jobs, default build)")]
    series = [("opt", "optimized kernel only", "#00b894", "^"),
              ("chunk128", "fixed chunk 128", "#f47230", "s"),
              ("rule", "rule", "#257de0", "o")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    for r, layout in enumerate(("paged", "contig")):
        for c, (s, b, title) in enumerate(sets):
            ax = axes[r, c]
            g = cells[(cells.set == s) & (cells.layout == layout)]
            if s != "in_sample":
                g = g[g.build == b]
            g = g.sort_values(["lengths", "batch", "ctx"], key=lambda x: x.map({"uniform": 0, "mixed": 1})
                              if x.name == "lengths" else x).reset_index(drop=True)
            x = np.arange(len(g))
            nm = int((g.lengths == "mixed").sum())
            if nm:
                ax.axvspan(len(g) - nm - 0.5, len(g) - 0.5, color="#999999", alpha=0.15, lw=0)
                ax.text(len(g) - nm / 2 - 0.5, 0.97, "mixed\nlengths", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7, color=INK2)
            for key, lab, col, mk in series:
                ax.plot(x, g[key], mk, color=col, ms=5 if key != "rule" else 4.5,
                        mfc=col if key == "rule" else "white", mew=1.2, label=lab, zorder=4 if key == "rule" else 3)
            ax.axhline(1.0, color=INK2, lw=0.8, zorder=1)
            ax.set_yscale("log")
            ax.set_title(f"{title}\n{layout}", loc="left", fontsize=8.5)
            ax.text(0.01, 0.97, f"rule: median {np.median(g.rule):.2f}x, worst {g.rule.max():.2f}x\n"
                    f"chunk 128: median {np.nanmedian(g.chunk128):.2f}x, worst {np.nanmax(g.chunk128):.2f}x",
                    transform=ax.transAxes, va="top", fontsize=7, color=INK)
            ticks = [f"{bt}x{ct}" for bt, ct in zip(g.batch, g.ctx)]
            step = max(1, len(g) // 14)
            ax.set_xticks(x[::step])
            ax.set_xticklabels(ticks[::step], rotation=60, fontsize=6)
            if c == 0:
                ax.set_ylabel("time / best measured variant")
    axes[0, 1].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    fig.text(0.01, 0.005, "Cells: batch x context (mean length for mixed cells), sorted. Best = fastest of the "
             "optimized kernel and every measured split-K chunk (64-512 in sample, 64-2048 out of "
             "sample). Median of jobs.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)

# ---------------------------------------------------------------------------------------


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=os.path.dirname(here))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    res = os.path.join(a.repo, "results")
    st = os.path.join(res, "stretch")
    plots = os.path.join(a.repo, "plots", "stretch")
    os.makedirs(plots, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    bench, occ, oos = load_all(res)
    print("GPUs:", sorted(set(bench.gpu) | (set(oos.gpu) if not oos.empty else set())))
    print("jobs per build:", {b: sorted(g.job.unique()) for b, g in bench.groupby("build")})
    if not oos.empty:
        print("out-of-sample jobs:", sorted(oos.job.unique()))

    occtab = occupancy_table(occ, st)
    occtab.to_csv(os.path.join(st, "splitk_occupancy.csv"), index=False, float_format="%.4g", lineterminator="\n")
    print("\n== occupancy (chunk kernels)")
    print(occtab[occtab.kernel.isin(["opt_chunk", "splitk_chunk"])].to_string(index=False))
    if not occtab.same_in_all_jobs.all():
        print("WARNING: occupancy differs between jobs of one build")
    com = occtab[occtab.build == "committed"].set_index(["kernel", "layout"])[["registers", "blocks_per_sm"]]
    dft = occtab[occtab.build == "default"].set_index(["kernel", "layout"])[["registers", "blocks_per_sm"]]
    if not com.empty and not dft.empty:
        print("committed jobs match the default build occupancy:", com.sort_index().equals(dft.sort_index()))
    for b in occtab.build.unique():
        o = occtab[occtab.build == b]
        print(f"  {b}: nonzero spill entries {o.nonzero_spill_entries.iloc[0]}")
    print("\n== kernels whose registers or blocks per SM differ from the default build (cap confounds)")
    base = dft.rename(columns={"registers": "default_regs", "blocks_per_sm": "default_bps"})
    for b in occtab.build.unique():
        if b in ("default", "committed") or base.empty:
            continue
        o = occtab[occtab.build == b].set_index(["kernel", "layout"])[["registers", "blocks_per_sm"]].join(base)
        o = o[(o.registers != o.default_regs) | (o.blocks_per_sm != o.default_bps)]
        print(f"-- {b}")
        print(o.reset_index().to_string(index=False))

    rt = ratio_table(bench, "layout")
    rt.to_csv(os.path.join(st, "splitk_ratio.csv"), index=False, float_format="%.4f", lineterminator="\n")
    rs = ratio_summary_with_occupancy(rt, occtab)
    rs.to_csv(os.path.join(st, "splitk_ratio_summary.csv"), index=False, float_format="%.4f", lineterminator="\n")
    print("\n== paged/contig ratio, layout mode (cells: median over jobs; summary over cells)")
    print(rs.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n== split-K chunk 128, the 1024-block cells, ordered pages")
    k = rt[(rt.impl == "cuda_splitk") & (rt.placement == "ordered") & (rt.blocks == 1024)]
    print(k[["build", "batch", "ctx", "jobs", "paged_over_contig", "min_over_jobs", "max_over_jobs"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for mode in ("latency", "splitk"):
        alt = ratio_table(bench, mode)
        alt = alt[(alt.impl == "cuda_opt") | (alt.chunk == 128)]
        print(f"\n-- cross-check, {mode} mode (split-K chunk 128 only)")
        print(ratio_summary(alt).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cells, summ = rule_table(bench, oos, a.repo, occtab)
    out = pd.concat([cells, summ], ignore_index=True)[list(cells.columns)]
    for c in ("cells", "batch", "ctx", "max_len", "total_tokens", "heads", "capacity", "jobs"):
        out[c] = out[c].astype("Int64")
    out.to_csv(os.path.join(st, "splitk_rule.csv"), index=False, float_format="%.4f", lineterminator="\n")
    print("\n== rule: time / best measured variant (summary over cells)")
    show = ["set", "build", "layout", "lengths", "row", "cells"] + SCORE_COLS
    print(summ[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n== rule misses (rule > 1.05) and all mixed cells")
    sel = cells[(cells.rule > 1.05) | (cells.lengths == "mixed")]
    print(sel[["set", "build", "layout", "lengths", "batch", "ctx", "max_over_mean", "capacity", "rule_pick",
               "best", "rule", "opt", "chunk128"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if not a.no_plots:
        plot_regcap(rt, occtab, os.path.join(plots, "fig_s3_regcap.png"))
        plot_rule(cells, os.path.join(plots, "fig_s3_rule.png"))
        print("\nwrote plots/stretch/fig_s3_regcap.png, plots/stretch/fig_s3_rule.png")


if __name__ == "__main__":
    main()
