#!/usr/bin/env python3
"""Stretch goals 1 and 2: victim rules and the admission watermark (analysis of the sweep).

Inputs
    summary    sweep_summary_<job>.csv from chtc/jobs/stretch_sweep.sh: one row per run.
               Its "# load_D:" comment gives D per trace.
    requests   sweep_requests_<job>.tar.gz (or the directory it unpacks to): one CSV per run,
               req/<name>.csv, name = <trace>__rate<rate>__pool<pool>__<rule>__wm<F>__seed<seed>.
    Defaults point at the local run in ../stretch-raw/sweep_local/.

Outputs
    results/stretch/policies_summary.csv   goal 1, one row per regime, trace, load, pool, rule.
    results/stretch/watermark_summary.csv  goal 2, one row per workload, rule, pool, F.
    plots/stretch/fig_s1_policies_drain.png   regime B: regenerated tokens against steps.
    plots/stretch/fig_s1_policies_rho.png     regimes A and C: wasted fraction and p95 latency
                                              against rho.
    plots/stretch/fig_s2_watermark.png        goal 2: steps against regenerated tokens, F as the
                                              parameter.

Definitions
    D          mean over requests of sum_{j=1..output_len} ceil((prompt_len + j) / 16).
    rho        rate * D / pool. Regime B: lmsys_500 at rate 0.25 and the synthetic traces at
               rates 0.5 and 0.4 (arrivals redrawn by --rate, so the trace arrival column is not
               used). Regime A: lmsys_5000 at rho < 1. Regime C: lmsys_5000 at rho > 1.
    wasted     regen_tokens / (prefill_tokens + generated_tokens), per run, then mean and sd.
    latency    finish_step - arrival + 1 steps. p95 uses the replay's convention: the
               ceil(0.95 n)-th smallest value.
    mid80      requests whose arrival rank (by arrival, then id) is in the middle 80%: the first
               and last 10% of arrivals are dropped (warm-up and drain). half1 / half2 split
               the mid80 requests at the median arrival rank; half_ratio = mean latency of half2
               / mean latency of half1, per seed, then averaged. Near 1 means stationary.
    stationary "yes" if half_ratio_mean <= 1.2, else "no" (regimes A and C only). Latency
               still grows across the trace at the "no" points, so they are not a steady state
               even when rho < 1. fig_s1_policies_rho draws them with hollow markers.
    small      requests in the lowest quarter of ceil((prompt_len + output_len) / 16) pages of
               the replayed requests (ties at the cut included). small_evict_share = evictions
               of small requests / all evictions.
    wins       per arrival seed, the rule against evict-newest on the same seed: wins = rule
               strictly lower, ties = equal. Lower is better for regen, steps and p95.
    W          watermark pages, ceil(F * pool) as in the scheduler.
    R*         break-even prefill speed, in tokens per decode step: R* = regen tokens saved /
               steps added, using means over seeds. Pricing a regenerated token at 1/R of a
               decode step, the larger F costs less when R < R*. "no cost": steps do not
               increase (p95 latency can still rise; see its column). "never": regen does not
               drop but steps increase. Against F = 0 ("vs_f0") and against the next smaller F
               ("vs_prev"). watermark_summary latency is over all requests (the summary's
               p95_latency_steps), not mid80.

Rerun (local)
    D:/courses/fall26/ece759/HPC-Project/.venv/Scripts/python.exe scripts/stretch_policies.py
    Other inputs: --summary PATH --requests PATH (tar.gz or directory).
"""
import argparse
import io
import math
import os
import re
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(os.path.dirname(ROOT), "stretch-raw", "sweep_local")

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
RULES = ["newest", "largest", "oldest", "smallest", "random", "maxrem", "minrem"]
# categorical slots in fixed order; markers are a second encoding (7 series on a scatter)
COLOR = {"newest": "#257de0", "largest": "#f47230", "smallest": "#00b894", "oldest": "#f2a600",
         "random": "#ee7fac", "maxrem": "#008a17", "minrem": "#6a4ce2"}
MARK = {"newest": "o", "largest": "s", "smallest": "^", "oldest": "D", "random": "X",
        "maxrem": "v", "minrem": "P"}
LABEL = {"newest": "newest", "largest": "largest", "oldest": "oldest", "smallest": "smallest",
         "random": "random", "maxrem": "max remaining (oracle)", "minrem": "min remaining (oracle)"}
WM_RULES = ["newest", "largest", "smallest"]
WM_POOLS = [256, 512, 1024]
B_RATE = {"lmsys_500": "0.25", "synthetic_uniform": "0.5", "synthetic_mixed": "0.4"}
HALF_RATIO_MAX = 1.2  # above this, a regime A or C point is marked as not stationary


def p95(values):
    v = np.sort(np.asarray(values))
    n = len(v)
    return float(v[(95 * n + 99) // 100 - 1])


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        head = [line for line in f if line.startswith("#")]
    d = {}
    for line in head:
        if line.startswith("# load_D:"):
            for kv in line.split(":", 1)[1].split():
                k, v = kv.split("=")
                d[k] = float(v)
    df = pd.read_csv(path, comment="#", dtype={"rate": str, "watermark": str})
    df["rate_f"] = df["rate"].astype(float)
    df["F"] = df["watermark"].astype(float)
    df["D"] = df["trace"].map(d)
    df["rho"] = (df["rate_f"] * df["D"] / df["pool_pages"]).round(2)
    df["wasted"] = df["regen_tokens"] / (df["prefill_tokens"] + df["generated_tokens"])
    df["W"] = [max(0, math.ceil(f * p - 1e-9)) for f, p in zip(df["F"], df["pool_pages"])]
    df["name"] = (df["trace"] + "__rate" + df["rate"] + "__pool" + df["pool_pages"].astype(str) + "__"
                  + df["policy"] + "__wm" + df["watermark"] + "__seed" + df["arrival_seed"].astype(str))
    return df, d


def regime(row):
    if row["trace"] in B_RATE:
        return "B" if row["rate"] == B_RATE[row["trace"]] else None
    return "A" if row["rho"] < 1 else "C"


def read_requests(path, wanted):
    """Yield (name, per-request DataFrame) for the runs in `wanted`, from the tarball (read once,
    in archive order, because seeking back in a gzip stream re-reads it) or an unpacked directory."""
    if os.path.isdir(path):
        sub = os.path.join(path, "req") if os.path.isdir(os.path.join(path, "req")) else path
        for name in wanted:
            yield name, pd.read_csv(os.path.join(sub, name + ".csv"), comment="#")
        return
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            name = os.path.basename(m.name)[:-4]
            if m.isfile() and m.name.endswith(".csv") and name in wanted:
                yield name, pd.read_csv(io.BytesIO(tar.extractfile(m).read()), comment="#")


def request_metrics(r, with_mid):
    out = {}
    pages = np.ceil((r["prompt_len"] + r["output_len"]) / 16)
    small = pages <= np.quantile(pages, 0.25)
    out["small_p95_latency"] = p95(r.loc[small, "latency_steps"])
    tot = r["evictions"].sum()
    out["small_evict_share"] = r.loc[small, "evictions"].sum() / tot if tot > 0 else np.nan
    out["small_max_evictions"] = int(r.loc[small, "evictions"].max())
    if with_mid:
        s = r.sort_values(["arrival", "id"]).reset_index(drop=True)
        n = len(s)
        mid = s.iloc[n // 10: n - n // 10]
        h = len(mid) // 2
        out["mid80_mean_latency"] = mid["latency_steps"].mean()
        out["mid80_p95_latency"] = p95(mid["latency_steps"])
        out["half1_mean_latency"] = mid["latency_steps"].iloc[:h].mean()
        out["half2_mean_latency"] = mid["latency_steps"].iloc[h:].mean()
        out["half_ratio"] = out["half2_mean_latency"] / out["half1_mean_latency"]
    return out


def ms(g, col):
    return g[col].mean(), g[col].std(ddof=1) if len(g) > 1 else 0.0


def policies_table(df, reqs):
    g1 = df[df["F"] == 0].copy()
    g1["regime"] = g1.apply(regime, axis=1)
    g1 = g1[g1["regime"].notna()].copy()
    wanted = dict(zip(g1["name"], g1["regime"].isin(["A", "C"])))
    extra = []
    for name, r in read_requests(reqs, wanted):
        m = request_metrics(r, wanted[name])
        m["name"] = name
        extra.append(m)
    if len(extra) != len(wanted):
        raise SystemExit(f"found {len(extra)} of {len(wanted)} per-request CSVs in {reqs}")
    g1 = g1.merge(pd.DataFrame(extra), on="name", how="left")
    keys = ["regime", "trace", "rate", "rho", "pool_pages"]
    rows = []
    for key, grp in g1.groupby(keys, sort=False):
        base = grp[grp["policy"] == "newest"].set_index("arrival_seed")
        for pol in RULES:
            g = grp[grp["policy"] == pol]
            if g.empty:
                continue
            rec = dict(zip(keys, key))
            rec.update(rule=pol, n_seeds=len(g), requests=int(g["requests"].iloc[0]))
            for col in ["evictions", "regen_tokens", "wasted", "steps", "mean_latency_steps",
                        "p95_latency_steps", "max_evictions_per_request", "small_p95_latency",
                        "small_evict_share"]:
                rec[col + "_mean"], rec[col + "_sd"] = ms(g, col)
            rec["max_evictions_per_request_max"] = int(g["max_evictions_per_request"].max())
            rec["small_max_evictions_max"] = int(g["small_max_evictions"].max())
            gs = g.set_index("arrival_seed")
            common = gs.index.intersection(base.index)
            for col, tag in [("regen_tokens", "regen"), ("steps", "steps"), ("p95_latency_steps", "p95")]:
                if pol == "newest":
                    rec[f"wins_{tag}_vs_newest"] = rec[f"ties_{tag}_vs_newest"] = ""
                else:
                    a, b = gs.loc[common, col], base.loc[common, col]
                    rec[f"wins_{tag}_vs_newest"] = int((a < b).sum())
                    rec[f"ties_{tag}_vs_newest"] = int((a == b).sum())
            if key[0] in ("A", "C"):
                for col in ["mid80_mean_latency", "mid80_p95_latency", "half1_mean_latency",
                            "half2_mean_latency", "half_ratio"]:
                    rec[col + "_mean"], rec[col + "_sd"] = ms(g, col)
                rec["stationary"] = "yes" if rec["half_ratio_mean"] <= HALF_RATIO_MAX else "no"
            rows.append(rec)
    out = pd.DataFrame(rows)
    order = {"B": 0, "A": 1, "C": 2}
    tr = {"lmsys_500": 0, "synthetic_uniform": 1, "synthetic_mixed": 2, "lmsys_5000": 3}
    out["_o"] = out["regime"].map(order) * 10 + out["trace"].map(tr)
    out["_r"] = out["rule"].map({p: i for i, p in enumerate(RULES)})
    out["_k"] = np.where(out["regime"] == "B", 0.0, out["rho"])  # B by pool, A and C by rho then pool
    out = out.sort_values(["_o", "_k", "pool_pages", "_r"]).drop(columns=["_o", "_r", "_k"])
    return out, g1


def watermark_table(df):
    w = df[df["policy"].isin(WM_RULES) & df["pool_pages"].isin(WM_POOLS)].copy()
    w["workload"] = None
    w.loc[(w["trace"] == "lmsys_500") & (w["rate"] == "0.25"), "workload"] = "lmsys_500 rate 0.25"
    for rho in (0.85, 0.95):
        w.loc[(w["trace"] == "lmsys_5000") & (w["rho"] == rho), "workload"] = f"lmsys_5000 rho {rho}"
    w = w[w["workload"].notna()]
    fs = sorted(w["F"].unique())
    w = w[w.groupby(["workload", "policy", "pool_pages"])["F"].transform("nunique") == len(fs)]
    rows = []
    for (wl, pol, pool), grp in w.groupby(["workload", "policy", "pool_pages"], sort=False):
        means = grp.groupby("F")[["regen_tokens", "steps"]].mean()
        base = grp[grp["F"] == 0].set_index("arrival_seed")
        prev = None
        for f in fs:
            g = grp[grp["F"] == f]
            rec = dict(workload=wl, rule=pol, pool_pages=pool, F=f, W=int(g["W"].iloc[0]), n_seeds=len(g))
            for col in ["evictions", "regen_tokens", "wasted", "steps", "p95_latency_steps",
                        "max_evictions_per_request"]:
                rec[col + "_mean"], rec[col + "_sd"] = ms(g, col)
            gs = g.set_index("arrival_seed")
            rec["seeds_regen_lower_vs_f0"] = int((gs["regen_tokens"] < base.loc[gs.index, "regen_tokens"]).sum())
            rec["seeds_steps_higher_vs_f0"] = int((gs["steps"] > base.loc[gs.index, "steps"]).sum())
            for tag, ref in [("vs_f0", 0.0), ("vs_prev", prev)]:
                if ref is None or f == ref:
                    rec[f"regen_saved_{tag}"] = rec[f"steps_added_{tag}"] = rec[f"r_star_{tag}"] = ""
                    rec[f"note_{tag}"] = ""
                    continue
                saved = means.loc[ref, "regen_tokens"] - means.loc[f, "regen_tokens"]
                added = means.loc[f, "steps"] - means.loc[ref, "steps"]
                rec[f"regen_saved_{tag}"], rec[f"steps_added_{tag}"] = round(saved, 1), round(added, 1)
                if added <= 0:
                    rec[f"r_star_{tag}"], rec[f"note_{tag}"] = "", "no cost"
                elif saved <= 0:
                    rec[f"r_star_{tag}"], rec[f"note_{tag}"] = "", "never"
                else:
                    rec[f"r_star_{tag}"], rec[f"note_{tag}"] = round(saved / added, 1), ""
            rows.append(rec)
            prev = f
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 8.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.5,
    })


def log_ticks(axis):
    """Label 1, 2, 3, 5 and 7 of every decade on a log axis, so narrow ranges still get labels."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0, 7.0)))
    axis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=(4.0, 6.0, 8.0, 9.0)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 10000 else f"{v:,.0f}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig_drain(pt, path):
    b = pt[pt["regime"] == "B"]
    traces = ["lmsys_500", "synthetic_uniform", "synthetic_mixed"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, t in zip(axes, traces):
        d = b[(b["trace"] == t) & (b["regen_tokens_mean"] > 0)]  # pools without eviction have no point
        for pol in RULES:
            s = d[d["rule"] == pol].sort_values("pool_pages")
            ax.plot(s["steps_mean"], s["regen_tokens_mean"], color=COLOR[pol], lw=0.8, alpha=0.6, zorder=1)
            ax.errorbar(s["steps_mean"], s["regen_tokens_mean"], xerr=s["steps_sd"], yerr=s["regen_tokens_sd"],
                        fmt=MARK[pol], ms=5, color=COLOR[pol], mec="white", mew=0.6, elinewidth=0.8,
                        capsize=0, label=LABEL[pol], zorder=2)
        nb = d[d["rule"] == "newest"]
        for _, r in nb.iterrows():
            ax.annotate(f"pool {int(r['pool_pages'])}", (r["steps_mean"], r["regen_tokens_mean"]),
                        xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax.xaxis)
        log_ticks(ax.yaxis)
        rate = B_RATE[t]
        ax.set_title(f"{t}, rate {rate}, {int(d['requests'].iloc[0])} requests", fontsize=9, loc="left")
        ax.set_xlabel("steps to drain (log)")
    axes[0].set_ylabel("regenerated tokens (log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=7.5)
    fig.suptitle("Regime B (overload drain): mean over 10 arrival seeds, bars = 1 sd. One point per rule and pool; "
                 "pools with no eviction are left out. Lower left is better.", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_rho(pt, path):
    a = pt[pt["regime"].isin(["A", "C"])]
    pools = sorted(a["pool_pages"].unique())
    fig, axes = plt.subplots(2, len(pools), figsize=(13, 6.2), sharex=True)
    for j, pool in enumerate(pools):
        d = a[a["pool_pages"] == pool]
        for pol in RULES:
            s = d[d["rule"] == pol].sort_values("rho")
            for i, (col, sd) in enumerate([("wasted_mean", "wasted_sd"),
                                           ("mid80_p95_latency_mean", "mid80_p95_latency_sd")]):
                ax = axes[i, j]
                ax.errorbar(s["rho"], s[col], yerr=s[sd], fmt="-", color=COLOR[pol], lw=1.2, elinewidth=0.7)
                st = s["stationary"] == "yes"
                ax.plot(s.loc[st, "rho"], s.loc[st, col], MARK[pol], ms=4.5, color=COLOR[pol], mec="white",
                        mew=0.5, label=LABEL[pol], zorder=3)
                ax.plot(s.loc[~st, "rho"], s.loc[~st, col], MARK[pol], ms=4.5, mfc="white", mec=COLOR[pol],
                        mew=1.0, zorder=3)
        for i in range(2):
            axes[i, j].axvline(1.0, color=INK2, lw=0.8, ls="--")
        axes[0, j].set_title(f"pool {pool} pages", fontsize=9, loc="left")
        axes[1, j].set_yscale("log")
        log_ticks(axes[1, j].yaxis)
        axes[1, j].set_xlabel("rho = rate x D / pool")
    axes[0, 0].set_ylabel("wasted fraction\nregen / (prefill + generated)")
    axes[1, 0].set_ylabel("p95 latency, middle 80%\nof arrivals (steps, log)")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(matplotlib.lines.Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=INK2, mew=1.0))
    l.append(f"hollow: not stationary (half_ratio > {HALF_RATIO_MAX:g})")
    fig.legend(h, l, loc="lower center", ncol=8, fontsize=7.5)
    fig.suptitle("lmsys_5000, 5000 requests, mean over 10 seeds, bars = 1 sd. Left of the dashed line: rho < 1 "
                 "(nominal load below capacity); right of it: rho > 1 (transient overload, depends on trace length).\n"
                 "Hollow markers: second-half mean latency is more than 1.2x the first half (half_ratio in "
                 "policies_summary.csv), so the point is not a steady state, even at rho < 1.",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(path)
    plt.close(fig)


def fig_watermark(wt, path):
    wls = list(dict.fromkeys(wt["workload"]))
    fig, axes = plt.subplots(len(wls), len(WM_POOLS), figsize=(13, 3.3 * len(wls)))
    axes = np.atleast_2d(axes)
    for i, wl in enumerate(wls):
        for j, pool in enumerate(WM_POOLS):
            ax = axes[i, j]
            d = wt[(wt["workload"] == wl) & (wt["pool_pages"] == pool)]
            for pol in WM_RULES:
                s = d[d["rule"] == pol].sort_values("F")
                ax.plot(s["regen_tokens_mean"], s["steps_mean"], marker=MARK[pol], ms=4, color=COLOR[pol],
                        mec="white", mew=0.5, label=LABEL[pol])
                one = s[np.isclose(s["F"], 0.01)]
                ax.plot(one["regen_tokens_mean"], one["steps_mean"], "o", ms=10, mfc="none",
                        mec=INK, mew=1.0, zorder=3)
                if pol == "newest":
                    for _, r in s.iterrows():
                        if r["F"] in (0.0, 0.05, 0.2):
                            ax.annotate(f"F={r['F']:g}", (r["regen_tokens_mean"], r["steps_mean"]),
                                        xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK2)
            ax.set_title(f"{wl}, pool {pool}", fontsize=8.5, loc="left")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            if j == 0:
                ax.set_ylabel("steps (mean of 10 seeds)")
            if i == len(wls) - 1:
                ax.set_xlabel("regenerated tokens (mean of 10 seeds)")
    axes[0, 0].plot([], [], "o", ms=10, mfc="none", mec=INK, label="F = 0.01 (vLLM default fraction)")
    axes[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Admission watermark F in {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2}, W = ceil(F x pool) pages. "
                 "Each curve runs from F = 0 (most regen) to F = 0.2; lower left is better.",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", default=os.path.join(RAW, "sweep_summary_local.csv"))
    ap.add_argument("--requests", default=os.path.join(RAW, "sweep_requests_local.tar.gz"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "stretch"))
    ap.add_argument("--plots", default=os.path.join(ROOT, "plots", "stretch"))
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.plots, exist_ok=True)

    df, d = load_summary(args.summary)
    print("load D:", d)
    print(f"{len(df)} runs in {args.summary}")
    pt, _ = policies_table(df, args.requests)
    wt = watermark_table(df)
    with open(os.path.join(args.results, "policies_summary.csv"), "w", newline="\n", encoding="utf-8") as f:
        f.write(f"# Stretch goal 1: victim rules. Source: {os.path.basename(args.summary)}. "
                "Definitions in scripts/stretch_policies.py.\n")
        f.write("# load_D: " + " ".join(f"{k}={v:g}" for k, v in d.items()) + "\n")
        pt.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    with open(os.path.join(args.results, "watermark_summary.csv"), "w", newline="\n", encoding="utf-8") as f:
        f.write(f"# Stretch goal 2: admission watermark. Source: {os.path.basename(args.summary)}. "
                "R* in tokens per decode step; the watermark pays off when prefill is slower than R*.\n")
        wt.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    style()
    fig_drain(pt, os.path.join(args.plots, "fig_s1_policies_drain.png"))
    fig_rho(pt, os.path.join(args.plots, "fig_s1_policies_rho.png"))
    fig_watermark(wt, os.path.join(args.plots, "fig_s2_watermark.png"))
    print(f"wrote {len(pt)} + {len(wt)} rows and 3 figures")


if __name__ == "__main__":
    main()
