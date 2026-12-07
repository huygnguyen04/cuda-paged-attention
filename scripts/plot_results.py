#!/usr/bin/env python3
"""Draw the report figures from the result CSVs (formats: docs/DESIGN.md section 6).

Reads from --results:  bench_gpu_*.csv  bench_cpu_*.csv  occupancy_*.csv
                       replay_summary_*.csv  steps/<trace>__<policy>__pool<N>.csv
Writes PNGs to --plots.

Each result file is one job. Across jobs we take the median of every job's own median and
show the min-max range. Results from different GPU or CPU models are never mixed: the model
with the most jobs is plotted and the others are listed on the console. A figure whose
input is missing is skipped with a message; the exit code is non-zero only if nothing at all
could be plotted.
"""
import argparse
import glob
import os
import re
import sys
import textwrap

import matplotlib
import matplotlib.lines
import matplotlib.patches
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
# One colour per implementation, used in every figure (validated adjacent-pair palette).
IMPLS = {
    "cpu_avx2":   ("#257de0", "o", "CPU AVX2 (1 thread)"),
    "omp":        ("#f47230", "s", "CPU OpenMP"),
    "cuda_basic": ("#00b894", "^", "CUDA basic"),
    "cuda_opt":   ("#6a4ce2", "D", "CUDA optimized"),
    "cuda_splitk": ("#ee7fac", "v", "CUDA split-K"),
}
POLICIES = {"newest": ("#257de0", "evict newest"), "largest": ("#f47230", "evict largest")}
KERNELS = ["cuda_basic", "cuda_opt", "cuda_splitk"]
LAYOUTS = [("contig", None, "", "contiguous"), ("paged", "ordered", "//", "paged, in order"),
           ("paged", "shuffled", "xx", "paged, shuffled")]
CONFIG = ["impl", "layout", "placement", "batch", "ctx", "chunk"]

# --paper: draw each figure at the width it is printed in the IEEE two-column report, so the
# fonts come out at their real size, and leave the hardware notes to the captions.
PAPER = False
TEXT_W, COL_W = 7.0, 3.45  # inches; IEEEtran \textwidth is 7.16 and \columnwidth 3.5


def pick(paper, screen):
    return paper if PAPER else screen


# ---------- reading ----------

def read_result(path):
    meta = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, _, value = line[1:].strip().partition("=")
            meta[key.strip()] = value.strip()
    df = pd.read_csv(path, comment="#")
    df["file"] = os.path.basename(path)
    return meta, df


def read_all(results, pattern):
    found = [read_result(p) for p in sorted(glob.glob(os.path.join(results, pattern)))]
    kept = [(meta, df) for meta, df in found if "--quick" not in meta.get("args", "")]
    if len(kept) < len(found):
        print(f"{pattern}: ignoring {len(found) - len(kept)} file(s) from --quick runs")
    return kept


def pick_model(files, key, what):
    """Keep the files of the hardware model with the most jobs and say what was left out."""
    if not files:
        return None, []
    groups = {}
    for meta, df in files:
        groups.setdefault(meta.get(key, "none"), []).append((meta, df))
    ranked = sorted(groups, key=lambda m: (-len(groups[m]), m))
    best = ranked[0]
    for other in ranked[1:]:
        print(f"{what}: leaving out {len(groups[other])} job(s) on '{other}'; plotting '{best}'")
    return best, groups[best]


def main_heads(df):
    """The benchmarks sweep batch and context at one head count; keep the commonest."""
    real = df[df["heads"] > 0] if not df.empty else df
    if real.empty or real["heads"].nunique() == 1:
        return df
    heads = real["heads"].mode()[0]
    print(f"several head counts found, plotting heads={heads}")
    return df[(df["heads"] == heads) | (df["heads"] == 0)]


def pow2_ylim(ax):
    """Extend a log2 axis to the enclosing powers of two, so every value sits between labelled ticks."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(2 ** np.floor(np.log2(lo)), 2 ** np.ceil(np.log2(hi)))


def floor_note(gpu_rows):
    """Launch floor: the empty-kernel time per launch, for the notes of kernel-time ratios."""
    f = gpu_rows[gpu_rows["impl"] == "cuda_empty"] if not gpu_rows.empty else gpu_rows
    if f.empty:
        return ""
    return f"; launch floor {f['median_us'].median():.1f} us per kernel (split-K launches 2, basic 3)"


def stack(files):
    return pd.concat([df for _, df in files], ignore_index=True) if files else pd.DataFrame()


def not_warm(df):
    return df[df["cache"] != "warm"] if "cache" in df else df


def agg(df, keys, col):
    """Median over jobs of each job's value, plus the min and max over jobs."""
    per_job = df.groupby(keys + ["file"])[col].median().reset_index()
    out = per_job.groupby(keys)[col].agg(med="median", lo="min", hi="max").reset_index()
    return out


# ---------- drawing helpers ----------

def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "legend.fontsize": 7.5,
    })
    if PAPER:
        plt.rcParams.update({
            "savefig.dpi": 300, "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
            "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
            "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
            "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
            "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
            "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.pad": 2, "ytick.major.pad": 2,
            "axes.labelpad": 2, "axes.titlepad": 4, "hatch.linewidth": 0.7,
            "legend.handlelength": 1.8, "legend.columnspacing": 1.2, "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
        })


def top_for(fig, rows=1):
    """Fraction of the figure height left for the axes under a figure-wide legend of `rows` rows."""
    return 1 - (0.06 + 0.17 * rows) / fig.get_figheight() if PAPER else 1 - 0.1 * rows


def finish(fig, plots, name, note, top=1.0):
    if PAPER:
        fig.tight_layout(rect=(0, 0, 1, top), pad=0.25, h_pad=0.8, w_pad=0.6)
        fig.savefig(os.path.join(plots, name))
        plt.close(fig)
        print("wrote", name)
        return
    width_chars = int(fig.get_figwidth() * 17)  # about 17 characters per inch at 7 pt
    lines = textwrap.wrap(note, width_chars)
    fig.text(0.01, 0.005, chr(10).join(lines), fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 + 0.028 * (len(lines) - 1), 1, top))
    fig.savefig(os.path.join(plots, name))
    plt.close(fig)
    print("wrote", name)


def panels(n, width=3.6, height=3.4, cols=None, **kw):
    cols = cols or min(n, 4)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False, **kw)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat


def line(ax, x, d, color, marker, label, linestyle="-", band=0.15):
    ax.plot(x, d["med"], color=color, marker=marker, markersize=pick(4, 5), linewidth=pick(1.4, 1.8),
            linestyle=linestyle, label=label, markeredgecolor="white", markeredgewidth=pick(0.4, 0.6))
    ax.fill_between(x, d["lo"], d["hi"], color=color, alpha=band, linewidth=0)


def kilo(v, _pos=None):
    """1024 -> 1K, so seven context ticks fit under a narrow panel."""
    v = int(round(v))
    return f"{v // 1024}K" if v >= 1024 and v % 1024 == 0 else str(v)


def log2_axis(ax, which, values):
    (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=2)
    if which == "x":
        # Label powers of two only; 1040 and 2064 would overprint 1024 and 2048.
        ticks = sorted(v for v in values if v > 0 and (int(v) & (int(v) - 1)) == 0) or sorted(values)
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(kilo) if PAPER else matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()


def plain_ticks():
    """1, 4, 16 rather than 1.00, 4.00, 16.00 on a log axis."""
    if PAPER:
        return matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}")
    return matplotlib.ticker.ScalarFormatter()


GRID2 = {"width": COL_W / 2, "height": 1.5, "cols": 2}  # 2x2 grid that fits one IEEE column


def outer_labels(axes, n, xlabel=None, ylabel=None, cols=2):
    """x label on the bottom row only, y label on the left column only."""
    for i, ax in enumerate(axes[:n]):
        if xlabel is not None:
            ax.set_xlabel(xlabel if i >= n - cols else "")
        if ylabel is not None:
            ax.set_ylabel(ylabel if i % cols == 0 else "")


def top_legend(fig, handles, labels=None, rows=1, ncol=None):
    """One legend for the whole figure, centred above the panels."""
    if labels is None:
        labels = [h.get_label() for h in handles]
    ncol = ncol or -(-len(handles) // rows)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.0),
               **({} if PAPER else {"fontsize": 7.5}))
    return top_for(fig, rows)


def hw_note(gpu=None, cpu=None, extra="", spread="band"):
    parts = []
    if cpu:
        parts.append(f"CPU: {cpu[0]} ({cpu[1]} job{'s' if cpu[1] != 1 else ''})")
    if gpu:
        parts.append(f"GPU: {gpu[0]} ({gpu[1]} job{'s' if gpu[1] != 1 else ''})")
    if extra:
        parts.append(extra)
    return "   |   ".join(parts) + f"   |   median over jobs, {spread} = min-max over jobs"


# ---------- figure 1: latency vs context ----------

def fig1(gpu_rows, cpu_rows, gpu_info, cpu_info, plots):
    parts = []
    omp_label = IMPLS["omp"][2]
    if not gpu_rows.empty:
        g = not_warm(gpu_rows[(gpu_rows["mode"] == "latency") & gpu_rows["impl"].str.startswith("cuda")])
        parts.append(g[g["layout"] == "contig"])
    if not cpu_rows.empty:
        c = not_warm(cpu_rows[cpu_rows["mode"] == "latency"])
        omp_threads = c[c["impl"] == "omp"]["threads"].max()  # the full-speed OpenMP point
        parts.append(c[(c["impl"] != "omp") | (c["threads"] == omp_threads)])
        if pd.notna(omp_threads):
            omp_label = f"CPU OpenMP ({int(omp_threads)} threads)"
    d = pd.concat(parts) if parts else pd.DataFrame()
    if d.empty:
        print("skip fig1: no latency rows")
        return False
    a = agg(d, ["impl", "batch", "ctx"], "wall_us")
    batches = sorted(a["batch"].unique())
    fig, axes = panels(len(batches), sharey=True, **pick(dict(GRID2, sharex=True), {}))
    for ax, b in zip(axes, batches):
        for impl, (color, marker, label) in IMPLS.items():
            s = a[(a["impl"] == impl) & (a["batch"] == b)].sort_values("ctx")
            if not s.empty:
                if PAPER:  # short names so the legend fits above one column
                    label = {"cpu_avx2": "CPU, 1 thread", "omp": f"OpenMP, {omp_label.split('(')[-1].rstrip(')')}"
                             if "(" in omp_label else "OpenMP"}.get(impl, label)
                line(ax, s["ctx"], s, color, marker, label if PAPER else (omp_label if impl == "omp" else label))
        log2_axis(ax, "x", a["ctx"].unique())
        ax.set_yscale("log")
        ax.set_title(f"batch {b}")
        ax.set_xlabel(pick("context (tokens)", "context length (tokens)"))
    axes[0].set_ylabel(pick("time per decode step (µs)", "latency per decode step (us, wall)"))
    if PAPER:
        outer_labels(axes, len(batches), "context (tokens)", "time per step (µs)")
    top = 1.0
    if PAPER:
        handles = [h for h in axes[0].get_legend_handles_labels()[0]]
        for ax in axes[1:]:  # batch 64 has no CPU lines, so take the handles from every panel
            for h in ax.get_legend_handles_labels()[0]:
                if h.get_label() not in [x.get_label() for x in handles]:
                    handles.append(h)
        top = top_legend(fig, handles, rows=2, ncol=3)
    else:
        axes[0].legend(fontsize=7.5)
    finish(fig, plots, "fig1_latency_vs_context.png", hw_note(gpu_info, cpu_info), top=top)
    return True


def fig1b(cpu_rows, cpu_info, plots):
    d = cpu_rows[(cpu_rows["mode"] == "threads") & (cpu_rows["impl"] == "omp")] if not cpu_rows.empty else cpu_rows
    if d.empty:
        print("skip fig1b: no OpenMP thread-scaling rows")
        return False
    d = not_warm(d).sort_values("threads").copy()
    if d.empty:
        print("skip fig1b: every thread-scaling row is cache=warm")
        return False
    base = d.groupby(["file", "batch", "ctx"])["wall_us"].transform("first")  # fewest threads
    d["speedup"] = base / d["wall_us"]
    tmin = d["threads"].min()
    ctx = d["ctx"].max()
    a = agg(d[d["ctx"] == ctx], ["batch", "threads"], "speedup")
    fig, ax = plt.subplots(figsize=pick((COL_W, 2.4), (4.8, 3.8)))
    colors = [v[0] for v in IMPLS.values()]
    for i, b in enumerate(sorted(a["batch"].unique())):
        s = a[a["batch"] == b].sort_values("threads")
        line(ax, s["threads"], s, colors[i % len(colors)], "osdv^"[i % 5], f"batch {b}")
    t = np.array(sorted(a["threads"].unique()))
    ax.plot(t, t / tmin, color=INK2, linestyle="--", linewidth=1.2, label="ideal")
    log2_axis(ax, "x", t)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(plain_ticks())
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel(f"speedup over {tmin} thread{'s' if tmin != 1 else ''}")
    if not PAPER:  # the caption carries the title in the report
        ax.set_title(f"OpenMP thread scaling, context {ctx}")
    ax.legend(**pick({"loc": "upper left"}, {"fontsize": 7.5}))
    top = d[(d["ctx"] == ctx) & (d["threads"] == d["threads"].max())]
    note = (f"{top['eff_gbps'].median():.0f} GB/s of K/V at {int(top['threads'].max())} threads; "
            "shared node, threads not pinned")
    finish(fig, plots, "fig1b_omp_scaling.png", hw_note(cpu=cpu_info, extra=note))
    return True


# ---------- figure 2: contiguous vs paged ----------

def layout_data(gpu_rows):
    d = gpu_rows[gpu_rows["mode"] == "layout"] if not gpu_rows.empty else gpu_rows
    return not_warm(d)


def variant_mask(d, layout, placement):
    m = d["layout"] == layout
    return m & (d["placement"] == placement) if placement else m


def layout_bars(fig_name, col, ylabel, title, gpu_rows, gpu_info, gpu_meta, plots, show_peak):
    d = layout_data(gpu_rows)
    if d.empty:
        print(f"skip {fig_name}: no layout rows")
        return False
    ctx = d["ctx"].max()
    a = agg(d[d["ctx"] == ctx], CONFIG, col)
    batches = sorted(a["batch"].unique())
    fig, axes = panels(len(batches), **pick(dict(GRID2, height=1.45, sharey=True), {"width": 3.8}))
    peak =pd.to_numeric(gpu_meta.get("gpu_peak_gbps"), errors="coerce")
    kernels = [k for k in KERNELS if k in set(a["impl"])]
    for ax, b in zip(axes, batches):
        s = a[a["batch"] == b]
        width = 0.26
        for j, (layout, placement, hatch, _) in enumerate(LAYOUTS):
            for i, k in enumerate(kernels):
                r = s[(s["impl"] == k) & variant_mask(s, layout, placement)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.bar(i + (j - 1) * width, r["med"], width * 0.92, color=IMPLS[k][0], hatch=hatch,
                       edgecolor="white", linewidth=pick(0.5, 0.8),
                       yerr=[[r["med"] - r["lo"]], [r["hi"] - r["med"]]], ecolor=INK2,
                       error_kw={"elinewidth": 0.9, "capsize": 2})
        read = s[s["impl"] == "cuda_read"]
        if not read.empty:
            ax.axhline(read["med"].iloc[0], color=INK, linewidth=pick(1.1, 1.3),
                       label=pick("read-only kernel", "cuda_read (reads only)"))
        if show_peak and np.isfinite(peak):
            ax.axhline(peak, color=INK2, linewidth=pick(1.0, 1.2), linestyle="--", label="nominal peak")
        ax.set_xticks(range(len(kernels)))
        ax.set_xticklabels([IMPLS[k][2].replace("CUDA ", "").replace("optimized", pick("opt.", "optimized"))
                            for k in kernels])
        ax.set_title(f"batch {b}")
    if PAPER and "GB/s" in ylabel:
        ax0 = axes[0]
        ax0.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v / 1000:g}"))
        ylabel = "bandwidth (TB/s)"
    axes[0].set_ylabel(ylabel)
    if PAPER:
        outer_labels(axes, len(batches), None, ylabel)
    # Grey swatches for the storage layout: the colour already names the kernel.
    handles = [matplotlib.patches.Patch(facecolor=pick("#999999", "#bbbbbb"), hatch=h, edgecolor="white",
                                        label=name) for _, _, h, name in LAYOUTS]
    handles += axes[0].get_legend_handles_labels()[0]
    top = top_legend(fig, handles, rows=2, ncol=3) if PAPER else 0.92
    if not PAPER:
        fig.legend(handles=handles, fontsize=7.5, loc="upper center", ncol=len(handles))
    finish(fig, plots, fig_name, hw_note(gpu_info, extra=f"{title}, context {ctx}", spread="error bar"), top=top)
    return True


def fig2c(gpu_rows, gpu_info, plots):
    d = layout_data(gpu_rows)
    d = d[d["impl"].isin(KERNELS)] if not d.empty else d
    up = gpu_rows[(gpu_rows["mode"] == "upload")] if not gpu_rows.empty else gpu_rows
    if d.empty and up.empty:
        print("skip fig2c: no layout or upload rows")
        return False
    ratios = []
    key = ["file", "impl", "batch", "ctx"]
    contig = d[d["layout"] == "contig"].groupby(key)["median_us"].median()
    for placement in ("ordered", "shuffled"):
        paged = d[(d["layout"] == "paged") & (d["placement"] == placement)].groupby(key)["median_us"].median()
        r = (paged / contig).dropna().rename("ratio").reset_index()
        r["placement"] = placement
        ratios.append(r)
    ratios = pd.concat(ratios) if ratios else pd.DataFrame()
    npanels = int(not ratios.empty) + int(not up.empty)
    if PAPER:  # stacked, to fit one column
        fig, axes = plt.subplots(npanels, 1, figsize=(COL_W, 2.25 * npanels), squeeze=False)
        axes = list(axes[:, 0])
    else:
        fig, axes = plt.subplots(1, npanels, figsize=(4.8 * npanels, 3.8), squeeze=False)
        axes = list(axes[0])
    if not ratios.empty:
        ax = axes.pop(0)
        batch = ratios["batch"].max()
        a = agg(ratios[ratios["batch"] == batch], ["impl", "placement", "ctx"], "ratio")
        for k in KERNELS:
            for placement, ls in (("ordered", "-"), ("shuffled", "--")):
                s = a[(a["impl"] == k) & (a["placement"] == placement)].sort_values("ctx")
                if not s.empty:
                    line(ax, s["ctx"], s, IMPLS[k][0], IMPLS[k][1], f"{IMPLS[k][2]}, {placement}", ls)
        ax.axhline(1.0, color=INK2, linewidth=1)
        log2_axis(ax, "x", a["ctx"].unique())
        ax.set_xlabel("context length (tokens)")
        ax.set_ylabel(pick("paged / contiguous time", "paged / contiguous kernel time"))
        ax.set_title(f"paged relative to contiguous, batch {batch}")
        if PAPER:
            # Colour = kernel, line style = page placement: two short legends instead of six entries.
            kern = [matplotlib.lines.Line2D([], [], color=IMPLS[k][0], marker=IMPLS[k][1], markersize=4,
                                            markeredgecolor="white", markeredgewidth=0.4, linewidth=1.4,
                                            label=IMPLS[k][2].replace("CUDA ", "")) for k in KERNELS]
            place = [matplotlib.lines.Line2D([], [], color=INK2, linestyle=ls, linewidth=1.2, label=p)
                     for p, ls in (("in order", "-"), ("shuffled", "--"))]
            first = ax.legend(handles=kern, loc="lower right", title="kernel", title_fontsize=7.5)
            ax.add_artist(first)
            ax.legend(handles=place, loc="lower center", title="pages", title_fontsize=7.5)
        else:
            ax.legend(fontsize=6.5)
    if not up.empty:
        ax = axes.pop(0)
        a = agg(up, ["batch", "ctx"], "median_us")
        ctxs = sorted(a["ctx"].unique())
        if PAPER:  # 1040 and 2064 overlap 1024 and 2048; the text discusses them separately
            ctxs = [c for c in ctxs if (int(c) & (int(c) - 1)) == 0]
        shades = plt.cm.Blues(np.linspace(0.4, 0.9, len(ctxs)))
        for c, shade in zip(ctxs, shades):
            s = a[a["ctx"] == c].sort_values("batch")
            line(ax, s["batch"], s, shade, "o", pick(kilo(c), f"context {c}"), band=pick(0.08, 0.15))
        log2_axis(ax, "x", a["batch"].unique())
        ax.set_xlabel("batch size")
        ax.set_ylabel(pick("table upload (µs)", "block-table upload (us)"))
        ax.set_title("per-step table upload")
        if PAPER:
            ax.legend(loc="upper left", ncol=2, title="context (tokens)", title_fontsize=7.5)
        else:
            ax.legend(fontsize=7)
    finish(fig, plots, "fig2c_paging_overhead.png",
           hw_note(gpu_info, extra="ratio of kernel times. Contiguous vs paged differs in the table lookup and in "
                   "data order; ordered vs shuffled isolates placement. Upload = copy + sync" + floor_note(gpu_rows)))
    return True


# ---------- figure 3: pages and evictions ----------

def fig3_pages(results, plots):
    paths = sorted(glob.glob(os.path.join(results, "steps", "*__*__pool*.csv")))
    runs = {}
    for p in paths:
        m = re.fullmatch(r"(.+)__(newest|largest)__pool(\d+)\.csv", os.path.basename(p))
        if m:
            runs[(m.group(1), m.group(2), int(m.group(3)))] = p
    if not runs:
        print("skip fig3_pages: no steps/<trace>__<policy>__pool<N>.csv files")
        return False
    for trace in sorted({k[0] for k in runs}):
        pools = sorted({k[2] for k in runs if k[0] == trace})
        if len(pools) > 4:  # smallest, middle, largest under the peak, and the largest
            pools = [pools[0], pools[len(pools) // 2 - 1], pools[-2], pools[-1]]
        fig, axes = panels(len(pools), **pick(GRID2, {"width": 3.9, "height": 3.2}))
        for ax, pool in zip(axes, pools):
            for policy, (color, label) in POLICIES.items():
                p = runs.get((trace, policy, pool))
                if p:
                    s = read_result(p)[1]
                    ax.plot(s["step"], s["pages_used"], color=color, linewidth=pick(1.0, 1.4), label=label)
            ax.axhline(pool, color=INK2, linestyle="--", linewidth=pick(1.0, 1.2), label="pool limit")
            ax.set_ylim(0, pool * 1.1)
            ax.set_title(pick(f"{pool} pages", f"pool of {pool} pages"))
            ax.set_xlabel("scheduler step")
            if PAPER:
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                    lambda v, _p: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"))
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        axes[0].set_ylabel("KV pages in use")
        if PAPER:
            outer_labels(axes, len(pools), "scheduler step", "pages in use")
            top = top_legend(fig, axes[0].get_legend_handles_labels()[0])
        else:
            fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=3)
            top = 0.9
        finish(fig, plots, f"fig3_pages_{trace}.png",
               f"trace: {trace}   |   scheduler replay: counts do not depend on the hardware", top=top)
    return True


def fig3_evictions(results, plots):
    files = read_all(results, "replay_summary_*.csv")
    d = stack(files)
    if d.empty:
        print("skip fig3_evictions: no replay_summary files")
        return False
    d = d[(d["evict_on_admit"] == 0) & (d["pool_pages"] > 0)].copy()
    d["trace"] = d["trace"].map(lambda t: os.path.splitext(os.path.basename(str(t)))[0])
    if PAPER:
        return evictions_paper(d, plots)
    for trace in sorted(d["trace"].unique()):
        t = d[d["trace"] == trace]
        fig, axes = plt.subplots(1, 3, figsize=pick((TEXT_W, 2.0), (12.3, 3.5)))
        for ax, (col, ylabel) in zip(axes, [("evictions", "evictions"),
                                            ("regen_tokens", "tokens regenerated"),
                                            ("steps", pick("steps to finish", "completion time (executed steps)"))]):
            a = agg(t, ["policy", "pool_pages"], col)
            for policy, (color, label) in POLICIES.items():
                s = a[a["policy"] == policy].sort_values("pool_pages")
                if not s.empty:
                    line(ax, s["pool_pages"], s, color, "os"[policy == "largest"], label)
            log2_axis(ax, "x", a["pool_pages"].unique())
            ax.set_xlabel("pool size (pages)")
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            if PAPER:  # 200000 -> 200K
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                    lambda v, _p: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"))
        top = 1.0
        if PAPER:
            top = top_legend(fig, axes[0].get_legend_handles_labels()[0])
        else:
            axes[0].legend(fontsize=7.5)
        rejected = int(t["rejected"].max())
        note = f"trace: {trace}   |   {len(files)} summary file(s), line = median, band = min-max"
        finish(fig, plots, f"fig3_evictions_{trace}.png",
               note + (f"   |   up to {rejected} request(s) too large for the smallest pool were removed" if rejected else ""),
               top=top)
    return True


METRICS = [("evictions", "evictions"), ("regen_tokens", "regen. tokens"), ("steps", "steps to finish")]


def evictions_paper(d, plots):
    """One-column versions: each trace is a column of three panels (evictions, regenerated
    tokens, steps); the synthetic traces share one figure, uniform on the left."""
    traces = sorted(d["trace"].unique())
    synthetic = sorted((t for t in traces if t.startswith("synthetic")), key=lambda t: "mixed" in t)
    groups = [(f"fig3_evictions_{t}.png", [t]) for t in traces if t not in synthetic]
    if synthetic:
        groups.append(("fig3_evictions_synthetic.png", synthetic))
    k_fmt = matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}")
    for name, group in groups:
        fig, axes = plt.subplots(3, len(group), figsize=(COL_W, 4.1), squeeze=False, sharex="col")
        for j, trace in enumerate(group):
            t = d[d["trace"] == trace]
            for i, (col, ylabel) in enumerate(METRICS):
                ax = axes[i, j]
                a = agg(t, ["policy", "pool_pages"], col)
                for policy, (color, label) in POLICIES.items():
                    s = a[a["policy"] == policy].sort_values("pool_pages")
                    if not s.empty:
                        line(ax, s["pool_pages"], s, color, "os"[policy == "largest"], label)
                log2_axis(ax, "x", a["pool_pages"].unique())
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(k_fmt)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
                if j == 0:
                    ax.set_ylabel(ylabel)
                if i == 2:
                    ax.set_xlabel("pool size (pages)")
            if len(group) > 1:
                axes[0, j].set_title(trace.replace("synthetic_", "") + " lengths")
        top = top_legend(fig, axes[0, 0].get_legend_handles_labels()[0])
        finish(fig, plots, name, "", top=top)
    return True


# ---------- figures 4 and 5: split-K, occupancy ----------

def fig4(gpu_rows, gpu_info, plots):
    if gpu_rows.empty:
        print("skip fig4: no GPU rows")
        return False
    d = not_warm(gpu_rows[(gpu_rows["layout"] == "contig") & gpu_rows["mode"].isin(["latency", "splitk"])])
    key = ["file", "mode", "batch", "ctx"]  # compare within one interleaved measurement
    opt = d[d["impl"] == "cuda_opt"].groupby(key)["median_us"].median().rename("opt_us")
    sk = d[d["impl"] == "cuda_splitk"].copy()
    sk = sk.join(opt, on=key).dropna(subset=["opt_us"])
    sk["speedup"] = sk["opt_us"] / sk["median_us"]
    if sk.empty:
        print("skip fig4: no cuda_splitk rows with a cuda_opt reference")
        return False
    by_ctx = sk[sk["mode"] == "latency"]
    by_chunk = sk[sk["mode"] == "splitk"]
    npanels = int(not by_ctx.empty) + int(not by_chunk.empty)
    if PAPER:  # stacked, to fit one column
        fig, axes = plt.subplots(npanels, 1, figsize=(COL_W, 0.3 + 2.0 * npanels), squeeze=False)
        axes = list(axes[:, 0])
    else:
        fig, axes = plt.subplots(1, npanels, figsize=(4.9 * npanels, 3.8), squeeze=False)
        axes = list(axes[0])
    colors = [v[0] for v in IMPLS.values()]
    if not by_ctx.empty:
        ax = axes.pop(0)
        chunk = by_ctx["chunk"].mode()[0]
        a = agg(by_ctx[by_ctx["chunk"] == chunk], ["batch", "ctx"], "speedup")
        for i, b in enumerate(sorted(a["batch"].unique())):
            s = a[a["batch"] == b].sort_values("ctx")
            line(ax, s["ctx"], s, colors[i % 5], "osdv^"[i % 5], f"batch {b}")
        ax.axhline(1.0, color=INK2, linewidth=1)
        log2_axis(ax, "x", a["ctx"].unique())
        ax.set_xlabel("context length (tokens)")
        ax.set_ylabel(pick("speedup over optimized", "split-K speed relative to cuda_opt"))
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(plain_ticks())
        ax.set_title(pick(f"by context length (chunk {chunk})", f"split-K vs one block per head (chunk {chunk}, contiguous)"))
        pow2_ylim(ax)
    if not by_chunk.empty:
        ax = axes.pop(0)
        ctx = by_chunk["ctx"].max()
        a = agg(by_chunk[by_chunk["ctx"] == ctx], ["batch", "chunk"], "speedup")
        for i, b in enumerate(sorted(a["batch"].unique())):
            s = a[a["batch"] == b].sort_values("chunk")
            line(ax, s["chunk"], s, colors[i % 5], "osdv^"[i % 5], f"batch {b}")
        ax.axhline(1.0, color=INK2, linewidth=1)
        log2_axis(ax, "x", a["chunk"].unique())
        ax.set_xlabel("chunk size (tokens)")
        ax.set_ylabel(pick("speedup over optimized", "split-K speed relative to cuda_opt"))
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(plain_ticks())
        ax.set_title(pick(f"by chunk size (context {kilo(ctx)})", f"effect of chunk size, context {ctx}, contiguous"))
        pow2_ylim(ax)
    if PAPER:
        top = top_legend(fig, fig.axes[0].get_legend_handles_labels()[0])
    else:
        fig.legend(*fig.axes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=4)
        top = 0.9
    finish(fig, plots, "fig4_splitk.png", top=top, note=hw_note(gpu_info, extra="kernel time; above 1 = split-K is faster" + floor_note(gpu_rows)))
    return True


def kernel_impl(name):
    """Which benchmark implementation an occupancy row belongs to (None for helper kernels)."""
    if "combine" in name:
        return None
    for impl in ("basic", "splitk", "opt", "read"):
        if impl in name:
            return "cuda_" + impl
    return None


def fig5(occ_files, occ_info, gpu_rows, gpu_info, gpu_meta, plots):
    occ = stack(occ_files)
    if occ.empty:
        print("skip fig5: no occupancy files")
        return False
    scale = 100 if occ["occupancy"].max() <= 1.0 else 1
    o = occ.groupby(["kernel", "layout"], sort=False).agg(
        occ=("occupancy", "median"), regs=("registers", "median"), blocks=("max_blocks_per_sm", "median")).reset_index()
    sms = pd.to_numeric(gpu_meta.get("gpu_sms"), errors="coerce")
    lat = None
    if not gpu_rows.empty and np.isfinite(sms):
        lat = not_warm(gpu_rows[(gpu_rows["mode"] == "latency") & (gpu_rows["layout"] == "contig")])
    two = int(lat is not None and not lat.empty)
    if PAPER:  # stacked, to fit one column
        fig, axes = plt.subplots(1 + two, 1, figsize=(COL_W, 2.3 + 2.0 * two), squeeze=False)
        axes = list(axes[:, 0])
    else:
        fig, axes = plt.subplots(1, 1 + two, figsize=(5.6 + 4.6 * two, 3.9), squeeze=False)
        axes = list(axes[0])
    ax = axes[0]
    kernels = list(dict.fromkeys(o["kernel"]))
    width = 0.38
    for j, (layout, hatch) in enumerate((("contig", ""), ("paged", "//"))):
        for i, k in enumerate(kernels):
            r = o[(o["kernel"] == k) & (o["layout"] == layout)]
            if r.empty:
                continue
            color = IMPLS.get(kernel_impl(k), ("#999999",))[0]
            x = i + (j - 0.5) * width
            ax.bar(x, r["occ"].iloc[0] * scale, width * 0.92, color=color, hatch=hatch, edgecolor="white", linewidth=pick(0.5, 0.8))
            ax.text(x, r["occ"].iloc[0] * scale + 1.5, f"{int(r['regs'].iloc[0])}", ha="center",
                    fontsize=pick(7, 6.5), color=pick(INK, INK2))
    ax.set_xticks(range(len(kernels)))
    if PAPER:  # basic_scores -> basic\nscores keeps the labels horizontal
        ax.set_xticklabels([k.replace("_", "\n", 1) for k in kernels], fontsize=7.5, linespacing=1.0)
        ax.set_ylim(0, 135)
        ax.set_ylabel("theoretical occupancy (%)")
        ax.set_title("occupancy per kernel (labels: registers per thread)")
        ax.legend(handles=[matplotlib.patches.Patch(facecolor="#999999", hatch=h, edgecolor="white", label=n)
                           for h, n in (("", "contiguous"), ("//", "paged"))], loc="upper right", ncol=2)
    else:
        ax.set_xticklabels(kernels, rotation=20, ha="right", fontsize=7.5)
        ax.set_ylim(0, 130)
        ax.set_ylabel("theoretical occupancy (% of max warps per SM)")
        ax.set_title("occupancy per kernel (numbers: registers per thread)")
        ax.legend(handles=[matplotlib.patches.Patch(facecolor="#bbbbbb", hatch=h, edgecolor="white", label=n)
                           for h, n in (("", "contiguous"), ("//", "paged"), ("", "grey: split-K combine kernel"))],
                  fontsize=7, loc="upper right", ncol=3)
    if lat is not None and not lat.empty:
        ax = axes[1]
        ctx = lat["ctx"].max()
        a = agg(lat[lat["ctx"] == ctx], ["impl", "batch"], "blocks")
        for impl in KERNELS:
            match = o[(o["layout"] == "contig") & o["kernel"].map(kernel_impl).eq(impl)]
            s = a[a["impl"] == impl].sort_values("batch")
            if match.empty or s.empty:
                continue
            capacity = sms * match["blocks"].iloc[0]
            s = s.assign(med=s["med"] / capacity, lo=s["lo"] / capacity, hi=s["hi"] / capacity)
            line(ax, s["batch"], s, IMPLS[impl][0], IMPLS[impl][1], IMPLS[impl][2])
        ax.axhline(1.0, color=INK2, linestyle="--", linewidth=pick(1.0, 1.2), label=pick("one full wave", "one full wave on the GPU"))
        if PAPER:
            log2_axis(ax, "x", a["batch"].unique())
        else:
            ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size")
        ax.set_ylabel(pick("grid size (waves)", "grid blocks / (SMs x resident blocks per SM)"))
        ax.set_title(pick(f"how full the GPU is, context {kilo(ctx)}", f"how full the GPU is, context {ctx}"))
        if PAPER:  # headroom above the split-K line for a two-column legend
            ax.set_ylim(top=ax.get_ylim()[1] * 100)
            ax.legend(loc="upper left", ncol=2, columnspacing=0.8)
        else:
            ax.legend(fontsize=7.5)
    finish(fig, plots, "fig5_occupancy.png", hw_note(occ_info, extra="theoretical occupancy, no hardware counters"))
    return True


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--plots", default="plots")
    ap.add_argument("--paper", action="store_true",
                    help="size figures for the two-column report (true-size fonts, notes left to captions)")
    args = ap.parse_args()
    global PAPER
    PAPER = args.paper
    os.makedirs(args.plots, exist_ok=True)
    style()

    gpu_name, gpu_files = pick_model(read_all(args.results, "bench_gpu_*.csv"), "gpu", "GPU benchmarks")
    cpu_name, cpu_files = pick_model(read_all(args.results, "bench_cpu_*.csv"), "cpu", "CPU benchmarks")
    gpu_rows = main_heads(stack(gpu_files)) if gpu_files else pd.DataFrame()
    cpu_rows = main_heads(stack(cpu_files)) if cpu_files else pd.DataFrame()
    gpu_info = (gpu_name, len(gpu_files)) if gpu_files else None
    cpu_info = (cpu_name, len(cpu_files)) if cpu_files else None
    gpu_meta = gpu_files[0][0] if gpu_files else {}

    occ_all = read_all(args.results, "occupancy_*.csv")
    same_gpu = [f for f in occ_all if f[0].get("gpu") == gpu_name]
    occ_name, occ_files = pick_model(same_gpu or occ_all, "gpu", "occupancy")
    occ_info = (occ_name, len(occ_files)) if occ_files else None
    if not gpu_meta and occ_files:
        gpu_meta = occ_files[0][0]

    done = [
        fig1(gpu_rows, cpu_rows, gpu_info, cpu_info, args.plots),
        fig1b(cpu_rows, cpu_info, args.plots),
        layout_bars("fig2_layout_latency.png", "median_us", "kernel time per launch (us)",
                    "kernel time", gpu_rows, gpu_info, gpu_meta, args.plots, show_peak=False),
        layout_bars("fig2_layout_bandwidth.png", "eff_gbps", "effective bandwidth (GB/s)",
                    "bytes of K, V, Q, O / kernel time", gpu_rows, gpu_info, gpu_meta, args.plots, show_peak=True),
        fig2c(gpu_rows, gpu_info, args.plots),
        fig3_pages(args.results, args.plots),
        fig3_evictions(args.results, args.plots),
        fig4(gpu_rows, gpu_info, args.plots),
        fig5(occ_files, occ_info, gpu_rows, gpu_info, gpu_meta, args.plots),
    ]
    if not any(done):
        sys.exit("nothing could be plotted: no usable result files in " + args.results)


if __name__ == "__main__":
    main()
