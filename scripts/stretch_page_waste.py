#!/usr/bin/env python3
"""Goal 7, stage A: internal fragmentation against page size, in closed form.

Method. A request with prompt_len p and output_len o holds p+j tokens at decode step
j = 1..o (the same convention as the replay: admission needs pages_for(p+1)). With
P-token pages it owns ceil((p+j)/P)*P token slots, of which (p+j) hold a token.
Per trace and page size P we sum over all requests and steps:
    used  = sum (p+j)
    alloc = sum ceil((p+j)/P)*P
    waste = alloc - used
Definition used in every "waste_pct" column (the headline):
    waste_pct      = 100 * waste / alloc      share of ALLOCATED memory holding no token,
                                              pooled over all request-steps (step-weighted)
    waste_over_used_pct = 100 * waste / used  the same waste relative to USED tokens.
An earlier draft estimate (computed as waste/used) gave 1.35 / 5.7 / 11.5 % at P=16/64/128
on lmsys_500. Those figures are this second ratio (1.33/(1-0.0133) = 1.35 etc.). The direct
recomputation 1.33 / 5.35 / 10.28 % is the first. The first is the share of memory that is
empty, so it is the one reported.

Per-request columns (req_*_pct): waste/alloc of one request over its own steps, then the
mean, median and 90th percentile over requests. Each request counts once, so these differ
from the pooled waste_pct, which weights each request by its number of steps (lmsys_500
at P=16: mean 7.45 %, median 3.39 %, pooled 1.33 %). The same earlier draft estimate gave
per-request medians on lmsys_500 of 3.5 % at P=16 and 14.5 % at P=64. They use the
waste/used ratio again. Under waste/alloc they are 3.39 % and 12.63 % (req_median_pct).
req_median_over_used_pct gives the waste/used version for comparison with the draft
(3.51 % and 14.45 %). Quote the waste/alloc medians.

Block-table length, two columns:
    table_entries_per_req  = mean over requests of ceil((prompt_len+output_len)/P). This is
                             the length of a request's block table at completion, the
                             largest it gets (no eviction). Each request counts once.
    table_entries_per_step = mean over all request-steps of ceil((p+j)/P). This is the
                             table length of a running request in an average decode step.
                             The two can differ a lot. Tables grow during a request, which
                             pulls the per-step mean below the completion value
                             (synthetic_uniform at P=16: 20.5 against 24.3). Long requests
                             run many steps with long tables, which pushes it above
                             (lmsys_500: 35.3 against 30.7; synthetic_mixed: 44.6 against
                             24.2). Use it for the per-step table-read cost.

Peak extra pages (no eviction, unlimited pool): the step-by-step page demand of a FCFS
replay with at most 256 running requests, admitted at their arrival step (or later if the
cap binds), each running o steps. Peak pages at size P is max over steps of
sum ceil((p+j)/P); "extra" is the peak at P minus the peak at P=1, in tokens
(peak_slots = peak_pages*P) and as a percentage. The peak at each P is taken at its own
busiest step. Arrivals come from the trace's arrival column when it has one (the two
synthetic traces, one arrival set). The LMSYS traces have none, so this script draws its
own: for seed s in 1-5, gaps are numpy default_rng(s).exponential(1/0.5) (rate 0.5 per
step) and arrival = int(cumsum of the gaps). peak_pages is the mean over the five seeds.
peak_extra_pct_vs_1_min and _max are the lowest and highest per-seed extra (equal to the
mean for the synthetic traces). The closed-form waste columns do not depend on arrivals.

These LMSYS arrivals are not the ones replay_sim draws. replay_sim --rate 0.5
--arrival-seed s hashes the request index with its own function, so the absolute LMSYS
peak_pages here differ from the replay's. Checked with build/local/replay_sim.exe
--executor sim --pool-pages 0 --rate 0.5 --arrival-seed s (peak_pages, mean over seeds 1-5):
lmsys_500 at P=16 is 4042.2 here and 3928.6 in the replay; lmsys_5000 is 5342.4 here and
5321.8 in the replay.
The synthetic traces were checked differently. Run replay_sim on them WITHOUT --rate, so it
uses their own arrival column, as this script does. Then the P=16 peak equals the replay's
(1704 for synthetic_uniform, 2249 for synthetic_mixed). With --rate 0.5 --arrival-seed 1,
replay_sim replaces those arrivals and gives different peaks (1399 and 2608).
For LMSYS, cite peak_extra_pct_vs_1 (and its min to max), not the absolute peak_pages.

Inputs : traces/lmsys_500.csv lmsys_5000.csv synthetic_uniform.csv synthetic_mixed.csv
         (lengths only)
Outputs: results/stretch/page_waste.csv, plots/stretch/fig_s7_page_waste.png
Caveats: arithmetic only. It assumes no eviction and one layer's token granularity;
         kernel efficiency, which penalises small pages in real systems, and the
         block-table cost (entries, reported) are not measured.
Deterministic: fixed seeds, no randomness beyond the stated Poisson arrivals.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = {"lmsys_500": "#257de0", "lmsys_5000": "#6a4ce2",
          "synthetic_uniform": "#f47230", "synthetic_mixed": "#00b894"}
TRACES = list(COLORS)
SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
MAX_RUNNING, RATE, ARRIVAL_SEEDS = 256, 0.5, [1, 2, 3, 4, 5]


def read_trace(path):
    df = pd.read_csv(path, comment="#")
    return df


def waste_stats(prompt, output, P):
    waste = alloc = used = 0
    per_req, per_req_used = [], []
    for p, o in zip(prompt, output):
        n = p + np.arange(1, o + 1, dtype=np.int64)
        a = -(-n // P) * P
        w = int((a - n).sum())
        waste += w
        alloc += int(a.sum())
        used += int(n.sum())
        per_req.append(w / a.sum())
        per_req_used.append(w / n.sum())
    pr = np.array(per_req)
    return dict(waste_pct=100 * waste / alloc, waste_over_used_pct=100 * waste / used,
                req_mean_pct=100 * pr.mean(), req_median_pct=100 * np.median(pr),
                req_median_over_used_pct=100 * np.median(per_req_used),
                req_p90_pct=100 * np.percentile(pr, 90), alloc_slots=alloc, used_slots=used,
                # mean block-table length over all request-steps: pages held / steps
                table_entries_per_step=alloc / P / int(np.sum(output)))


def schedule(arrivals, output):
    """FCFS start step per request with at most MAX_RUNNING running at a time."""
    order = np.argsort(arrivals, kind="stable")
    start = np.zeros(len(arrivals), dtype=np.int64)
    ends = []  # sorted end steps (exclusive) of running requests
    import heapq
    heap = []
    t = 0
    for i in order:
        t = max(t, int(arrivals[i]))
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        while len(heap) >= MAX_RUNNING:
            t = heapq.heappop(heap)
        start[i] = t
        heapq.heappush(heap, t + int(output[i]))
    return start


def peak_pages(prompt, output, start, P):
    horizon = int((start + output).max()) + 1
    demand = np.zeros(horizon, dtype=np.int64)
    for p, o, s in zip(prompt, output, start):
        n = p + np.arange(1, o + 1, dtype=np.int64)
        demand[s:s + o] += -(-n // P)
    return int(demand.max())


def peaks(df):
    """Peak pages per page size: a list with one value per arrival set."""
    prompt = df.prompt_len.to_numpy(np.int64)
    output = df.output_len.to_numpy(np.int64)
    if "arrival" in df.columns:
        arrivals = [df.arrival.to_numpy(np.int64)]
    else:
        arrivals = []
        for seed in ARRIVAL_SEEDS:
            rng = np.random.default_rng(seed)
            arrivals.append(np.cumsum(rng.exponential(1.0 / RATE, len(df))).astype(np.int64))
    starts = [schedule(a, output) for a in arrivals]
    return {P: [peak_pages(prompt, output, st, P) for st in starts] for P in SIZES}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--csv", default="results/stretch/page_waste.csv")
    ap.add_argument("--png", default="plots/stretch/fig_s7_page_waste.png")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.png), exist_ok=True)

    rows = []
    for name in TRACES:
        df = read_trace(os.path.join(args.traces, name + ".csv"))
        pk = peaks(df)  # per page size: one peak per arrival set
        prompt, output = df.prompt_len.to_numpy(np.int64), df.output_len.to_numpy(np.int64)
        for P in SIZES:
            r = waste_stats(prompt, output, P)
            mean_peak, mean_peak_1 = float(np.mean(pk[P])), float(np.mean(pk[1]))
            per_seed = [100 * (p_ * P - p1) / p1 for p_, p1 in zip(pk[P], pk[1])]
            r.update(trace=name, page_tokens=P, requests=len(df),
                     table_entries_per_req=float(np.mean(-(-(prompt + output) // P))),
                     peak_pages=mean_peak, peak_slots=mean_peak * P,
                     peak_extra_slots_vs_1=mean_peak * P - mean_peak_1,
                     peak_extra_pct_vs_1=100 * (mean_peak * P - mean_peak_1) / mean_peak_1,
                     peak_extra_pct_vs_1_min=min(per_seed), peak_extra_pct_vs_1_max=max(per_seed))
            rows.append(r)
    cols = ["trace", "page_tokens", "requests", "waste_pct", "waste_over_used_pct", "req_mean_pct",
            "req_median_pct", "req_median_over_used_pct", "req_p90_pct", "alloc_slots", "used_slots",
            "table_entries_per_req", "table_entries_per_step",
            "peak_pages", "peak_slots", "peak_extra_slots_vs_1", "peak_extra_pct_vs_1",
            "peak_extra_pct_vs_1_min", "peak_extra_pct_vs_1_max"]
    out = pd.DataFrame(rows)[cols]
    with open(args.csv, "w", newline="\n") as f:
        f.write("# Goal 7 stage A (scripts/stretch_page_waste.py). Closed form, no eviction.\n")
        f.write("# waste_pct = 100*(alloc-used)/alloc over all request-steps j=1..output_len, "
                "alloc=sum ceil((prompt+j)/P)*P, used=sum (prompt+j).\n")
        f.write("# waste_over_used_pct = 100*(alloc-used)/used (the ratio an earlier draft estimate quoted).\n")
        f.write("# req_*_pct: per-request waste/alloc, mean / median / 90th percentile over requests "
                "(each request counts once; waste_pct weights each request by its steps).\n")
        f.write("# req_median_over_used_pct: per-request median of waste/used. The earlier draft estimate's "
                "medians (3.5% at P=16, 14.5% at P=64 on lmsys_500) are this ratio; quote req_median_pct.\n")
        f.write("# table_entries_per_req = mean over requests of ceil((prompt+output)/P): the block-table "
                "length at completion (the largest it gets), each request counted once.\n")
        f.write("# table_entries_per_step = mean over all request-steps of ceil((prompt+j)/P): the table "
                "length of a running request in an average decode step. Not the same as the line above.\n")
        f.write("# peak_*: FCFS replay, unlimited pool, max 256 running; peak_extra is relative to the P=1 "
                "peak (in token slots). peak_pages is the mean over arrival sets; "
                "peak_extra_pct_vs_1_min/_max are the lowest/highest per-seed extra.\n")
        f.write("# peak arrivals: synthetic traces use their own arrival column (one set). LMSYS traces have "
                "none, so this script draws Poisson arrivals at 0.5 per step, seeds 1-5 "
                "(numpy default_rng(seed).exponential(1/0.5), arrival=int(cumsum)).\n")
        f.write("# These are not replay_sim's arrivals (--rate 0.5 --arrival-seed 1-5), so LMSYS absolute "
                "peak_pages differ from the replay (lmsys_500 P=16: 4042.2 here, 3928.6 replay mean; "
                "lmsys_5000: 5342.4 vs 5321.8). "
                "For LMSYS cite peak_extra_pct_vs_1 (min to max), not peak_pages.\n")
        f.write("# Synthetic traces match the replay at P=16 (1704 and 2249) only when replay_sim is run "
                "without --rate, so it uses their own arrival column; with --rate 0.5 they give "
                "different peaks (1399 and 2608 at seed 1).\n")
        out.to_csv(f, index=False, float_format="%.4f", lineterminator="\n")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for name in TRACES:
        s = out[out.trace == name]
        a1.plot(s.page_tokens, s.waste_pct, "o-", color=COLORS[name], label=name, lw=1.8, ms=4)
        a2.plot(s.page_tokens, s.peak_extra_pct_vs_1, "o-", color=COLORS[name], label=name, lw=1.8, ms=4)
    a1.axvline(16, color=INK2, ls=":", lw=1)
    a2.axvline(16, color=INK2, ls=":", lw=1)
    for ax, t in ((a1, "Empty share of allocated KV memory\n(pooled over request-steps)"),
                  (a2, "Extra peak memory vs 1-token pages\n(no eviction)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels(SIZES)
        ax.set_xlabel("page size (tokens)")
        ax.set_ylabel("percent")
        ax.set_title(t, fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Arithmetic only: no eviction, kernel efficiency not measured. Dotted line: 16 tokens "
             "(the project's page size).\n"
             "LMSYS peaks use this script's own Poisson arrivals (0.5/step, seeds 1-5, "
             "mean plotted; min-max in the CSV), not the replay's. Cite the percentages, not absolute pages.",
             fontsize=7, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(args.png, dpi=150)

    show = out[out.page_tokens.isin([1, 16, 32, 64, 128])]
    print(show[["trace", "page_tokens", "waste_pct", "waste_over_used_pct", "req_median_pct",
                "req_median_over_used_pct", "table_entries_per_req", "table_entries_per_step",
                "peak_pages", "peak_extra_pct_vs_1", "peak_extra_pct_vs_1_min",
                "peak_extra_pct_vs_1_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
