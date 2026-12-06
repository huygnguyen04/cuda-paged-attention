#!/usr/bin/env python3
"""Stretch goal 4, phase 1: price regeneration with a break-even prefill speed.

Method (accounting only; the schedule is NOT re-simulated under the price)
    The committed replays charge one unit per decode step and nothing for regenerated
    tokens.  Here a regenerated token costs 1/R of a decode step, where R is the prefill
    throughput in tokens per decode-step time:

        T(R) = steps + regen_tokens / R

    For two configurations A and B the ranking by T flips at
        R* = (regen_A - regen_B) / (steps_B - steps_A)
    and a flip exists only if R* > 0, i.e. one configuration has fewer steps but more
    regenerated tokens.  Otherwise one configuration is cheaper at every R ("dominates").
    The pairs are the ones the committed sweep compares: evict-newest vs evict-largest at
    every trace and pool, and evict-at-admission on vs off (evict-largest) at LMSYS pools
    512 and 1024.  Admission-on vs evict-newest is added as an extra labelled pair.

What is not priced
    Only regeneration is priced.  First-admission prompt prefill is not: it is the same in
    every configuration of a trace (133,163 tokens on LMSYS), so it cancels in R*, but it
    would add prefill_tokens / R to every T(R) curve.  The y-axis ratios in the figure
    therefore overstate regeneration relative to a fully priced completion time.
    At LMSYS pools 2048 and 4096 the run is arrival-bound: arrivals come at 0.25 per step
    and the last request is admitted at step 2112 of 2780.  In a wall-clock system idle
    capacity would absorb part of the regeneration, so the priced curves there are an
    upper bound.

Attention-weighted sensitivity
    Replace "steps" by W = sum of attn_us over steps / u, where u is the mean attn_us per
    step over both configurations of the pair.  W is in units of an average decode step.
    d_weighted_steps = W_B - W_A.  Total page-steps (KV pages read by attention, summed
    over steps) are identical for newest and largest in all 14 pairs (d_page_steps = 0),
    so the weighting does not add attention work.  It reflects per-step cost that depends
    on batch shape and launch count, plus timing noise.
    Noise is estimated from the 4 committed replay jobs (attn_ms in each replay_summary
    file; job 9257438.0 equals the step-CSV sums, checked).  The test is done in ms,
    not in steps, because u differs between pools (uniform: about 0.031 ms per step at
    pool 256, 0.097 ms at pool 2048), so a step count from one pair cannot be compared
    with a step count from another.
      * d_attn_ms = attn_B - attn_A per job; the CSV gives its mean, min and max.  The
        d_weighted_steps columns (mean, sd, min, max) are for display only.
      * noise_floor_ms = the largest |d_attn_ms| over the 4 jobs on the trace's
        identical-schedule pair (LMSYS pool 4096, uniform pool 2048).  synthetic_mixed has
        no identical-schedule pair, so it has no floor of its own.  noise_floor_steps is
        the same floor in that pair's step units, for display only.
    weighted_verdict, in order of precedence:
      * "identical schedule" when the unweighted schedules match;
      * "within noise" when d_attn_ms changes sign across jobs, or |mean| <= the trace's
        noise_floor_ms, or (no floor) |mean| is below every measured floor_ms;
      * "no noise floor: untested (4/4 sign only)" on a trace with no floor;
      * "same sign in 4/4 jobs, above floor" otherwise.
    breakeven_R_attn_weighted uses the 4-job mean of d_weighted_steps.  It is not computed
    when the unweighted steps are equal, or when the row is within noise.
    The identical uniform pair shows the same sign in all 4 jobs (about -0.5 steps), so
    a 4/4 sign alone is weak evidence; that is why the floor is also applied.  The ms
    floor assumes noise does not grow with run length; that is not tested (inferred).
    The uniform 256 and 512 weighted flips keep their sign in all 4 jobs and their 4-job
    means exceed the floor.  At 512 one job (-0.31 steps, -0.016 ms) is inside the
    floor, and the identical uniform pair leans the same way.  They are unexplained and
    not established as either real or noise.

Inputs   results/replay_summary_<job>.csv (all jobs; counts must match across jobs) and
         results/steps/<trace>__<policy>__pool<N>.csv (job 9257438.0 only).
Outputs  results/stretch/price_breakeven.csv, plots/stretch/fig_s4_priced.png.

Caveats  R is a free parameter.  The shaded band in the figure (300-1000 tokens per step)
         is an UNVERIFIED assumption taken from the goal text; no prefill speed was
         measured.  Swap-vs-recompute and the watermark / new-victim-rule break-evens
         need other goals' outputs or an assumed copy bandwidth and are not done here.
"""
import argparse
import glob
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
POLICIES = {"newest": ("#257de0", "evict newest"), "largest": ("#f47230", "evict largest")}
ADMIT_COLOR = "#6a4ce2"
BAND = (300, 1000)  # tokens per decode step; UNVERIFIED assumption from the goal text
KEYS = ["trace", "policy", "evict_on_admit", "pool_pages", "placement"]
IDX = ["trace", "policy", "evict_on_admit", "pool_pages"]
COUNTS = ["steps", "evictions", "regen_tokens", "prefill_tokens"]
STEP_JOB = "9257438.0"  # job that wrote results/steps/*.csv


def load_summary(results):
    """Return (counts of the step-CSV job, attn_ms per job, number of jobs)."""
    paths = sorted(glob.glob(os.path.join(results, "replay_summary_*.csv")))
    frames = [pd.read_csv(p, comment="#", dtype={"job": str}) for p in paths]
    for f in frames[1:]:
        a = frames[0].set_index(KEYS)[COUNTS]
        b = f.set_index(KEYS)[COUNTS]
        common = a.index.intersection(b.index)
        assert (a.loc[common] == b.loc[common]).all().all(), "counts differ between jobs"
    allj = pd.concat(frames)
    allj = allj[allj.placement == "ordered"]  # shuffled rows repeat the same counts
    df = allj[allj.job == STEP_JOB].set_index(IDX).sort_index()
    attn = allj.pivot_table(index=IDX, columns="job", values="attn_ms")
    assert attn.notna().all().all(), "a job is missing an ordered row"
    return df, attn, len(paths)


def step_csv(results, trace, policy, pool):
    path = os.path.join(results, "steps", f"{trace}__{policy}__pool{pool}.csv")
    return pd.read_csv(path, comment="#") if os.path.exists(path) else None


def breakeven(sa, ra, sb, rb):
    """Return (R*, outcome) comparing A against B; cost = steps + regen / R."""
    ds, dr = sb - sa, ra - rb  # A cheaper at large R iff ds > 0 (A has fewer steps)
    if ds == 0 and dr == 0:
        return np.nan, "identical"
    if ds == 0:
        return np.nan, "no flip: " + ("B" if dr > 0 else "A") + " dominates (equal steps, fewer regen)"
    r = dr / ds
    if r > 0:
        return r, "flip"
    if dr == 0:
        return np.nan, "no flip: " + ("A" if ds > 0 else "B") + " dominates (equal regen, fewer steps)"
    fewer = "A" if (ds > 0) else "B"
    return np.nan, f"no flip: {fewer} dominates (fewer steps and fewer regen)"


def build_table(df, attn, results):
    rows = []

    def add(kind, trace, pool, ka, kb, la, lb):
        a, b = df.loc[ka], df.loc[kb]
        sa, ra, sb, rb = int(a.steps), int(a.regen_tokens), int(b.steps), int(b.regen_tokens)
        rstar, outcome = breakeven(sa, ra, sb, rb)
        cheaper_inf = la if sa < sb else lb if sb < sa else "tie"
        cheaper_low = la if ra < rb else lb if rb < ra else "tie"
        # Weighted steps per job: u = mean attn per step over both configs of the pair.
        ta, tb = attn.loc[ka], attn.loc[kb]
        u = (ta + tb) / (sa + sb)
        dw = (tb - ta) / u  # Series over jobs
        # Step CSVs (job STEP_JOB, eviction-at-admission off only): check sums, page-steps.
        dps = ""
        ca = step_csv(results, trace, ka[1], pool) if ka[2] == 0 else None
        cb = step_csv(results, trace, kb[1], pool) if kb[2] == 0 else None
        if ca is not None and cb is not None:
            for c, t in ((ca, ta), (cb, tb)):
                assert abs(c.attn_us.sum() / 1000 - t[STEP_JOB]) < 1e-2, "step CSV != summary"
            dps = int(cb.pages_used.sum() - ca.pages_used.sum())
        dms = tb - ta  # attention time difference per job, ms
        rows.append(dict(
            comparison=kind, trace=trace, pool_pages=pool, config_a=la, config_b=lb,
            steps_a=sa, steps_b=sb, regen_a=ra, regen_b=rb,
            cheaper_at_R_inf=cheaper_inf, cheaper_at_R_small=cheaper_low,
            breakeven_R=round(rstar, 1) if np.isfinite(rstar) else "", outcome=outcome,
            d_page_steps=dps,
            d_weighted_steps=round(dw[STEP_JOB], 2),
            d_weighted_steps_mean=round(dw.mean(), 2), d_weighted_steps_sd=round(dw.std(ddof=1), 2),
            d_weighted_steps_min=round(dw.min(), 2), d_weighted_steps_max=round(dw.max(), 2),
            d_attn_ms_mean=round(dms.mean(), 4), d_attn_ms_min=round(dms.min(), 4),
            d_attn_ms_max=round(dms.max(), 4),
            _dw=dw, _dms=dms))

    for trace in sorted(df.index.get_level_values(0).unique()):
        pools = sorted(df.xs((trace, "newest", 0)).index)
        for p in pools:
            if (trace, "largest", 0, p) in df.index:
                add("newest_vs_largest", trace, p, (trace, "newest", 0, p),
                    (trace, "largest", 0, p), "evict-newest", "evict-largest")
    for p in (512, 1024):
        k_on, k_off, k_new = ("lmsys_500", "largest", 1, p), ("lmsys_500", "largest", 0, p), ("lmsys_500", "newest", 0, p)
        add("admit_on_vs_off", "lmsys_500", p, k_on, k_off, "largest+evict-at-admission", "evict-largest")
        add("admit_on_vs_newest", "lmsys_500", p, k_on, k_new, "largest+evict-at-admission", "evict-newest")

    # Noise floor per trace, in ms: largest |attn_B - attn_A| over jobs on the trace's
    # identical-schedule pair.  The step-unit floor is kept for display only, because u
    # differs between pools and a step count is not comparable across pairs.
    floor_ms, floor_steps = {}, {}
    for r in rows:
        if r["outcome"] == "identical":
            t = r["trace"]
            floor_ms[t] = max(floor_ms.get(t, 0.0), float(r["_dms"].abs().max()))
            floor_steps[t] = max(floor_steps.get(t, 0.0), float(r["_dw"].abs().max()))
    min_floor_ms = min(floor_ms.values())
    for r in rows:
        dw, dms = r.pop("_dw"), r.pop("_dms")
        f = floor_ms.get(r["trace"])
        none = "none (no identical-schedule pair)"
        r["noise_floor_ms"] = round(f, 4) if f is not None else none
        r["noise_floor_steps"] = round(floor_steps[r["trace"]], 2) if f is not None else none
        m_ms = abs(float(dms.mean()))
        if r["outcome"] == "identical":
            verdict, wtxt = "identical schedule", "identical schedule"
        elif (dms > 0).any() and (dms < 0).any():
            verdict, wtxt = "within noise: sign changes across jobs", "within noise"
        elif f is not None and m_ms <= f:
            verdict, wtxt = "within noise: |mean ms| <= noise_floor_ms", "within noise"
        elif f is None and m_ms <= min_floor_ms:
            verdict = "within noise: |mean ms| below every measured floor"
            wtxt = "not computed: below every measured floor"
        elif r["steps_a"] == r["steps_b"]:
            verdict = ("no noise floor: untested (4/4 sign only)" if f is None
                       else f"same sign in {len(dw)}/{len(dw)} jobs, above floor")
            wtxt = "not computed: equal unweighted steps"
        else:
            verdict = ("no noise floor: untested (4/4 sign only)" if f is None
                       else f"same sign in {len(dw)}/{len(dw)} jobs, above floor")
            rs, wo = breakeven(0.0, r["regen_a"], float(dw.mean()), r["regen_b"])
            wtxt = f"{rs:.1f}" if np.isfinite(rs) else wo
        r["breakeven_R_attn_weighted"] = wtxt
        r["weighted_verdict"] = verdict
    return pd.DataFrame(rows)


def draw(df, plots, prefill, last_admit, n_steps_4096):
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
    pools = [128, 256, 512, 1024, 2048]
    fig, axes = plt.subplots(1, len(pools), figsize=(3.4 * len(pools), 3.6), sharex=True)
    R = np.logspace(np.log10(64), np.log10(16384), 300)
    for ax, p in zip(axes, pools):
        ref = df.loc[("lmsys_500", "newest", 0, p)].steps  # common denominator: newest at R = inf
        curves = [("newest", 0, POLICIES["newest"][0], "-", "evict newest"),
                  ("largest", 0, POLICIES["largest"][0], "-", "evict largest")]
        if ("lmsys_500", "largest", 1, p) in df.index:
            curves.append(("largest", 1, ADMIT_COLOR, "--", "largest + evict-at-admission"))
        T = {}
        for pol, adm, col, ls, lab in curves:
            r = df.loc[("lmsys_500", pol, adm, p)]
            T[(pol, adm)] = (r.steps + r.regen_tokens / R) / ref
            ax.plot(R, T[(pol, adm)], color=col, linestyle=ls, linewidth=1.8, label=lab)
        ax.axvspan(*BAND, color="#999999", alpha=0.18, linewidth=0)
        # break-even marks: any crossing between two plotted curves
        keys = list(T)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                d = T[keys[i]] - T[keys[j]]
                idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
                for k in idx:
                    ra, rb = df.loc[("lmsys_500",) + (keys[i][0], keys[i][1], p)], df.loc[("lmsys_500",) + (keys[j][0], keys[j][1], p)]
                    rs, _ = breakeven(int(ra.steps), int(ra.regen_tokens), int(rb.steps), int(rb.regen_tokens))
                    y = (ra.steps + ra.regen_tokens / rs) / ref
                    ax.plot([rs], [y], "o", color=INK, markersize=6, markerfacecolor="white", zorder=5)
                    ax.annotate(f"R*={rs:,.0f}", (rs, y), textcoords="offset points", xytext=(4, 6), fontsize=7.5)
        ax.set_xscale("log")
        ax.set_title(f"LMSYS, {p} pages" + (" (arrival-bound)" if p >= 2048 else ""))
        ax.set_xlabel("R: prefill tokens per decode step")
    axes[0].set_ylabel("T(R) / steps of evict-newest")
    axes[0].legend(loc="upper right", fontsize=7.5)
    axes[2].legend(loc="center right", fontsize=7.5)
    for ax in axes:
        ax.text(np.sqrt(BAND[0] * BAND[1]), ax.get_ylim()[1], "unverified\nassumed band",
                fontsize=6.5, color=INK2, ha="center", va="top")
    note = ("Priced completion time T(R) = steps + regenerated tokens / R, from the committed 500-request LMSYS "
            f"replays (H200, job {STEP_JOB}); accounting only, the schedule is not re-simulated under the price. "
            f"Only regeneration is priced: first-admission prefill ({prefill:,} tokens, the same in every "
            "configuration) cancels in R* but would add prefill/R to every curve, so the ratios overstate "
            "regeneration. "
            f"Shaded band = {BAND[0]}-{BAND[1]} tokens per step, an UNVERIFIED assumption from the goal text, "
            "not a measured prefill speed. Circles mark break-even R*; where none is drawn, "
            "one policy is cheaper at every R. Pools 128-1024 with 2048 for reference "
            "(4096 pages has no eviction and is identical). "
            f"At 2048-4096 pages the run is arrival-bound (last admission at step {last_admit:,} of "
            f"{n_steps_4096:,}), so the priced curves there are an upper bound.")
    lines = textwrap.wrap(note, int(fig.get_figwidth() * 17))
    fig.text(0.01, 0.005, "\n".join(lines), fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 + 0.028 * (len(lines) - 1), 1, 1))
    os.makedirs(plots, exist_ok=True)
    fig.savefig(os.path.join(plots, "fig_s4_priced.png"))
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(root, "results"))
    ap.add_argument("--out-tables", default=os.path.join(root, "results", "stretch"))
    ap.add_argument("--plots", default=os.path.join(root, "plots", "stretch"))
    a = ap.parse_args()
    df, attn, njobs = load_summary(a.results)
    print(f"summary rows: {len(df)}; counts verified identical across {njobs} jobs")
    table = build_table(df, attn, a.results)
    os.makedirs(a.out_tables, exist_ok=True)
    out = os.path.join(a.out_tables, "price_breakeven.csv")
    table.to_csv(out, index=False, lineterminator="\n")
    print("wrote", out, f"({len(table)} rows)")
    print(table[["trace", "pool_pages", "comparison", "breakeven_R", "outcome",
                 "d_weighted_steps_mean", "d_attn_ms_mean", "noise_floor_ms",
                 "breakeven_R_attn_weighted", "weighted_verdict"]].to_string(index=False))
    lm = df.xs("lmsys_500")
    prefill = int(lm.prefill_tokens.unique()[0])
    assert lm.prefill_tokens.nunique() == 1, "LMSYS prefill differs between configurations"
    s4096 = step_csv(a.results, "lmsys_500", "newest", 4096)
    last_admit = int(s4096.step[s4096.admitted > 0].max())
    draw(df, a.plots, prefill, last_admit, len(s4096))
    print(f"wrote fig_s4_priced.png (LMSYS prefill {prefill}, last admission step {last_admit} of {len(s4096)})")


if __name__ == "__main__":
    main()
