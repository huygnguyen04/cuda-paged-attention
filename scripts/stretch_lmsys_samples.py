#!/usr/bin/env python3
"""Stretch goal 5: how stable is the largest/newest regenerated-token ratio across LMSYS samples?

Method. The local LMSYS-Chat-1M shard is read with pyarrow. Conversations are visited in a
seeded random order and turned into (prompt_len, output_len) with exactly the rules of
scripts/extract_lmsys_lengths.py (GPT-2 tiktoken, one message at a time, context cap 2048,
skip conversations without a final assistant reply or with an empty prompt or reply). The
first POOL usable conversations form the pool. Sample sets:
  all          : 20 disjoint samples of 500 consecutive usable conversations of the pool
  per group    : the pool is split by one attribute and each group is cut into disjoint
                 samples of 500 (at most 20 per group, fewer when the group is small):
                 most common language / other languages, most common model / other models,
                 single-turn / multi-turn (turns = number of user messages).
                 The most common language and the most common model are chosen by row count
                 over the whole shard, before the usable filter, not among the pool.
Every sample is written as a lengths-only trace to a scratch folder (never into the repo) and
replayed with build/local/replay_sim.exe (--executor sim --rate 0.25 --arrival-seed 1
--fit-pages 128) at pools 256, 512 and 1024 under both policies. Before the run the script
checks that replay_sim reproduces the committed lmsys_500 rows of replay_summary_9257438.0.csv
at pool 512.

Inputs : data/lmsys-chat-1m/lmsys-data.parquet (outside the repo), build/local/replay_sim.exe,
         traces/lmsys_500.csv, results/replay_summary_9257438.0.csv
Outputs: results/stretch/lmsys_samples.csv  one row per (set, sample, pool)
         results/stretch/lmsys_groups.csv   per (set, pool, samples_used): n, ratio mean, sd (n-1),
                                            sem, min, max. samples_used is "all samples" or
                                            "without sample 0".
         results/stretch/lmsys_paired.csv   per (set, samples_used, pool pair): the change of the
                                            ratio between two pool sizes, taken per sample, with its
                                            mean, sd, sem, sign count and correlation.
         plots/stretch/fig_s5_lmsys_spread.png

Sample 0 of the "all" set is the committed trace. The "all" set uses the same seed (759), the
same shard and the same skip rules as scripts/extract_lmsys_lengths.py, so its sample 0 is the
first 500 usable conversations, which is traces/lmsys_500.csv row for row. The script compares
the two and records the result in the column is_lmsys_500 of lmsys_samples.csv. The headline
of the project (largest regenerates 1.7-2.2x the tokens of newest) came from that trace. So
only samples 1 and up are new evidence, and lmsys_groups.csv gives every spread both with and
without sample 0. When the match holds, sample k >= 1 of any set, group sets included, shares
no conversation with traces/lmsys_500.csv, because member k*500 of a set has a pool position of
at least k*500. Sample 0 of a group set can share conversations with it; members_in_lmsys_500
counts them.

Caveats.
- Everything is within one of six shards. Language and model are used only to form groups in
  memory; no name, ID or text is printed or written, and groups carry generic labels.
- Samples inside one set are disjoint. The group sets and the "all" set draw on the same
  tokenized pool, so they overlap each other. Do not add or average them as if independent.
- Groups are homogeneous by construction, and the ratio of two regenerated-token totals does
  not combine linearly. A group mean is not a share of the "all" mean. Compare groups only with
  each other at the same pool size, and read each pool size separately: the order of two groups
  can change between pool sizes.
- The same samples are replayed at every pool size. To judge whether the ratio changes with the
  pool, use the per-sample change in lmsys_paired.csv, not two separate standard errors. The
  per-sample ratio can move a lot between pools even when its mean does not (see the column
  corr), so a flat mean is not a stable ratio.
- All samples share one arrival schedule (arrival seed 1; gap k depends only on the seed and k).
  The sd (n-1) is therefore the spread of the ratio over length samples at that schedule. It
  does not include variation from the arrival seed.
- The tokenized pool is 30000 usable conversations (--pool-size). A set with fewer than 10000
  members gives fewer than 20 samples. The n_samples column says how many.
"""
import argparse
import csv
import os
import subprocess
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import tiktoken

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLOR = "#6a4ce2"
POOLS = [256, 512, 1024]
POLICIES = ["newest", "largest"]
N_SAMPLE, MAX_SAMPLES, CAP, SEED = 500, 20, 2048, 759
GROUPS = [
    ("lang_top", "most common language"), ("lang_other", "other languages"),
    ("model_top", "most common model"), ("model_other", "other models"),
    ("single", "single-turn"), ("multi", "multi-turn"),
]
LABEL = dict(GROUPS, all="all conversations")


def usable_pool(path, pool_size, seed, cap):
    """Return arrays prompt, output, turns, lang_top, model_top for the first usable conversations."""
    t = pq.read_table(path, columns=["conversation", "model", "language"])
    lang = t["language"].to_pylist()
    model = t["model"].to_pylist()
    top_lang = max(set(lang), key=lang.count)
    top_model = max(set(model), key=model.count)
    enc = tiktoken.get_encoding("gpt2")
    count = lambda s: len(enc.encode(s or "", disallowed_special=()))
    col = t["conversation"]
    rows = []
    for idx in np.random.default_rng(seed).permutation(t.num_rows):
        if len(rows) == pool_size:
            break
        conv = col[int(idx)].as_py()
        if len(conv) < 2 or conv[-1]["role"] != "assistant":
            continue
        prompt = sum(count(m["content"]) for m in conv[:-1])
        output = count(conv[-1]["content"])
        if prompt < 1 or output < 1:
            continue
        if prompt + output > cap:
            output = min(output, cap - 1)
            prompt = min(prompt, cap - output)
        turns = sum(m["role"] == "user" for m in conv)
        rows.append((prompt, output, turns, lang[idx] == top_lang, model[idx] == top_model))
    a = np.array(rows, dtype=np.int64)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(bool), a[:, 4].astype(bool)


def replay(exe, trace, policy, pool, summary):
    if os.path.exists(summary):
        os.remove(summary)  # the binary appends; start fresh so only this run's row is read
    subprocess.run([exe, "--executor", "sim", "--trace", trace, "--policy", policy, "--pool-pages", str(pool),
                    "--rate", "0.25", "--arrival-seed", "1", "--fit-pages", "128", "--summary-csv", summary],
                   capture_output=True, text=True, check=True)
    with open(summary, newline="") as f:
        lines = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(lines))[-1]  # columns are read by name; the layout may gain columns


def write_trace(path, prompt, output):
    with open(path, "w", newline="\n") as f:
        f.write("id,prompt_len,output_len\n")
        f.writelines("%d,%d,%d\n" % (i, p, o) for i, (p, o) in enumerate(zip(prompt, output)))


def check_reproduction(exe, repo, scratch):
    with open(os.path.join(repo, "results/replay_summary_9257438.0.csv"), newline="") as f:
        committed = list(csv.DictReader(l for l in f if not l.startswith("#")))
    for pol in POLICIES:
        want = [r for r in committed if r["trace"] == "lmsys_500" and r["policy"] == pol and r["pool_pages"] == "512"
                and r["evict_on_admit"] == "0" and r["placement"] == "ordered" and r["rate"] == "0.25"
                and r["arrival_seed"] == "1"]
        assert len(want) == 1, "committed row not found"
        got = replay(exe, os.path.join(repo, "traces/lmsys_500.csv"), pol, 512, os.path.join(scratch, "check.csv"))
        for k in ("steps", "admissions", "evictions", "regen_tokens", "peak_pages", "requests", "rejected"):
            assert got[k] == want[0][k], f"{pol} {k}: replay {got[k]} vs committed {want[0][k]}"
        print(f"reproduced committed lmsys_500 {pol} pool 512: evictions {got['evictions']} regen {got['regen_tokens']}")


def committed_lengths(repo):
    """Lengths of traces/lmsys_500.csv in id order, as two int arrays (comment lines skipped)."""
    with open(os.path.join(repo, "traces", "lmsys_500.csv"), newline="") as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith("#")))
    rows.sort(key=lambda r: int(r["id"]))
    return np.array([int(r["prompt_len"]) for r in rows]), np.array([int(r["output_len"]) for r in rows])


def sets_of(prompt, output, masks):
    """Map set key -> (list of disjoint samples as arrays of pool positions, number of members)."""
    sets = {"all": np.arange(len(prompt))}
    for key, _ in GROUPS:
        sets[key] = np.flatnonzero(masks[key])
    out = {}
    for key, idx in sets.items():
        k = min(MAX_SAMPLES, len(idx) // N_SAMPLE)
        out[key] = ([idx[i * N_SAMPLE:(i + 1) * N_SAMPLE] for i in range(k)], len(idx))
    return out


# Each summary row is computed twice: over every sample, and without sample 0.
SUBSETS = [("all samples", lambda r: True), ("without sample 0", lambda r: r["sample"] > 0)]
SET_LABELS = [LABEL["all"]] + [g[1] for g in GROUPS]


def summarize(rows, members):
    out = []
    for lab in SET_LABELS:
        for pool in POOLS:
            for used, keep in SUBSETS:
                sel = [r for r in rows if r["set"] == lab and r["pool_pages"] == pool and keep(r)]
                if not sel:
                    continue
                rat = np.array([r["ratio_regen_largest_over_newest"] for r in sel
                                if r["ratio_regen_largest_over_newest"] != ""], float)
                sd = rat.std(ddof=1) if len(rat) > 1 else None
                out.append({
                    "set": lab, "pool_pages": pool, "samples_used": used,
                    "n_samples": len(sel), "requests": len(sel) * N_SAMPLE, "set_members_in_pool": members[lab],
                    "n_with_ratio": len(rat),
                    "ratio_mean": round(rat.mean(), 3) if len(rat) else "",
                    "ratio_sd": round(sd, 3) if sd is not None else "",
                    "ratio_sem": round(sd / np.sqrt(len(rat)), 3) if sd is not None else "",
                    "ratio_min": round(rat.min(), 3) if len(rat) else "",
                    "ratio_max": round(rat.max(), 3) if len(rat) else "",
                    "largest_gt_newest_in": int((rat > 1).sum()),
                    "mean_pages_per_request": round(float(np.mean([r["mean_pages_per_request"] for r in sel])), 2),
                    "mean_evictions_newest": round(float(np.mean([int(r["evictions_newest"]) for r in sel])), 1),
                    "mean_evictions_largest": round(float(np.mean([int(r["evictions_largest"]) for r in sel])), 1),
                })
    return out


PAIRS = [(256, 512), (512, 1024), (256, 1024)]


def paired(rows):
    """Per-sample change of the ratio between two pool sizes. Samples without a ratio at either pool are dropped."""
    out = []
    for lab in SET_LABELS:
        for used, keep in SUBSETS:
            for lo, hi in PAIRS:
                a, b = {}, {}
                for r in rows:
                    v = r["ratio_regen_largest_over_newest"]
                    if r["set"] == lab and v != "" and keep(r):
                        if r["pool_pages"] == lo:
                            a[r["sample"]] = v
                        elif r["pool_pages"] == hi:
                            b[r["sample"]] = v
                ks = sorted(set(a) & set(b))
                if not ks:
                    continue
                x, y = np.array([a[k] for k in ks], float), np.array([b[k] for k in ks], float)
                d = y - x
                n = len(d)
                sd = d.std(ddof=1) if n > 1 else None
                sem = sd / np.sqrt(n) if sd is not None else None
                corr = float(np.corrcoef(x, y)[0, 1]) if n > 2 and x.std() > 0 and y.std() > 0 else None
                out.append({  # "+ 0.0" turns a rounded -0.0 into 0.0
                    "set": lab, "samples_used": used, "pool_from": lo, "pool_to": hi, "n_samples": n,
                    "change_mean": round(float(d.mean()), 3) + 0.0,
                    "change_sd": round(sd, 3) if sd is not None else "",
                    "change_sem": round(sem, 3) if sem is not None else "",
                    "change_over_sem": round(float(d.mean()) / sem, 2) + 0.0 if sem else "",
                    "up_in": int((d > 0).sum()),
                    "corr": round(corr, 3) + 0.0 if corr is not None else "",
                })
    return out


def print_paired(pairs):
    """One line per set and samples_used: mean change +/- sem, samples up, and correlation, for each pool pair."""
    for used, _ in SUBSETS:
        print(f"-- change of the ratio between pools, per sample, {used}: mean +/- sem, up in k of n, r = correlation")
        for lab in SET_LABELS:
            cells = []
            for lo, hi in PAIRS:
                r = next((x for x in pairs if x["set"] == lab and x["samples_used"] == used
                          and x["pool_from"] == lo and x["pool_to"] == hi), None)
                cells.append(f"{lo}->{hi}: {r['change_mean']:+.3f} +/- {r['change_sem']:.3f} up {r['up_in']} of {r['n_samples']} r={r['corr']:+.2f}"
                             if r else f"{lo}->{hi}: -")
            print(f"{lab:22s} " + " | ".join(cells))


def print_table(summary):
    """One line per set and samples_used, with all pool sizes: mean (sd) [min-max]."""
    for used, _ in SUBSETS:
        print(f"-- ratio largest/newest, {used}: mean (sd) [min-max], n = samples")
        for lab in SET_LABELS:
            cells = []
            for pool in POOLS:
                r = next((x for x in summary if x["set"] == lab and x["pool_pages"] == pool and x["samples_used"] == used), None)
                cells.append(f"pool {pool}: {r['ratio_mean']:.3f} ({r['ratio_sd']:.3f}) [{r['ratio_min']:.3f}-{r['ratio_max']:.3f}] n={r['n_samples']}"
                             if r else f"pool {pool}: -")
            print(f"{lab:22s} " + " | ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--parquet", default=os.path.join(root, "..", "data", "lmsys-chat-1m", "lmsys-data.parquet"))
    ap.add_argument("--exe", default=os.path.join(root, "build", "local", "replay_sim.exe"))
    ap.add_argument("--scratch", required=True, help="folder for the lengths-only traces (outside the repo)")
    ap.add_argument("--pool-size", type=int, default=30000, help="usable conversations to tokenize")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    os.makedirs(args.scratch, exist_ok=True)
    os.makedirs(os.path.join(root, "results", "stretch"), exist_ok=True)
    os.makedirs(os.path.join(root, "plots", "stretch"), exist_ok=True)

    check_reproduction(args.exe, root, args.scratch)
    prompt, output, turns, lang_top, model_top = usable_pool(args.parquet, args.pool_size, args.seed, CAP)
    masks = {"lang_top": lang_top, "lang_other": ~lang_top, "model_top": model_top, "model_other": ~model_top,
             "single": turns == 1, "multi": turns > 1}
    sets = sets_of(prompt, output, masks)
    members = {LABEL[k]: n for k, (_, n) in sets.items()}

    # Is sample 0 of the "all" set the committed trace? Record the answer; do not assume it.
    cp, co = committed_lengths(root)
    is_500 = (len(cp) == N_SAMPLE and len(prompt) >= N_SAMPLE
              and bool((prompt[:N_SAMPLE] == cp).all() and (output[:N_SAMPLE] == co).all()))
    print(f"sample 0 of the all set equals traces/lmsys_500.csv row for row: {is_500}")

    rows = []
    for key, (samples, _) in sets.items():
        for s, idx in enumerate(samples):
            trace = os.path.join(args.scratch, f"{key}_{s:02d}.csv")
            write_trace(trace, prompt[idx], output[idx])
            pages = np.ceil((prompt[idx] + output[idx]) / 16)
            for pool in POOLS:
                res = {p: replay(args.exe, trace, p, pool, os.path.join(args.scratch, "sum.csv")) for p in POLICIES}
                n, l = res["newest"], res["largest"]
                rows.append({
                    "set": LABEL[key], "sample": s, "pool_pages": pool,
                    "is_lmsys_500": int(key == "all" and s == 0 and is_500),
                    "members_in_lmsys_500": int((idx < N_SAMPLE).sum()) if is_500 else "",
                    "mean_prompt": round(float(prompt[idx].mean()), 1), "mean_output": round(float(output[idx].mean()), 1),
                    "mean_pages_per_request": round(float(pages.mean()), 2),
                    "evictions_newest": n["evictions"], "evictions_largest": l["evictions"],
                    "regen_newest": n["regen_tokens"], "regen_largest": l["regen_tokens"],
                    "steps_newest": n["steps"], "steps_largest": l["steps"],
                    "ratio_regen_largest_over_newest": round(int(l["regen_tokens"]) / int(n["regen_tokens"]), 4)
                    if int(n["regen_tokens"]) else "",
                })
    keys = list(rows[0])
    sample_csv = os.path.join(root, "results", "stretch", "lmsys_samples.csv")
    with open(sample_csv, "w", newline="\n") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    summary = summarize(rows, members)
    with open(os.path.join(root, "results", "stretch", "lmsys_groups.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print_table(summary)

    pairs = paired(rows)
    with open(os.path.join(root, "results", "stretch", "lmsys_paired.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, list(pairs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    print_paired(pairs)

    plot(rows, os.path.join(root, "plots", "stretch", "fig_s5_lmsys_spread.png"))


def plot(rows, path):
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    })
    has_500 = any(r["is_lmsys_500"] == 1 for r in rows)
    # (tick name, set label, drop sample 0). The second column repeats "all" without sample 0.
    cols = [("all", LABEL["all"], False)]
    if has_500:
        cols.append(("all, without sample 0", LABEL["all"], True))
    cols += [(g[1], g[1], False) for g in GROUPS]
    fig_h = 4.9
    fig, axes = plt.subplots(1, len(POOLS), figsize=(16, fig_h), sharey=True)
    for ax, pool in zip(axes, POOLS):
        ticks = []
        for i, (name, lab, drop0) in enumerate(cols):
            pts = [(r["sample"], r["ratio_regen_largest_over_newest"]) for r in rows
                   if r["set"] == lab and r["pool_pages"] == pool and r["ratio_regen_largest_over_newest"] != ""
                   and not (drop0 and r["sample"] == 0)]
            n = len(pts)
            ticks.append(f"{textwrap.fill(name, 10)}\nn={n}\n{n * N_SAMPLE} req.")
            if not pts:
                continue
            vals = np.array([p[1] for p in pts], float)
            x = i + np.random.default_rng(i).uniform(-0.12, 0.12, n)
            ax.scatter(x, vals, s=9, color=COLOR, alpha=0.35, linewidths=0)
            if lab == LABEL["all"] and not drop0 and has_500:  # ring the committed trace
                for (s, _), xi, v in zip(pts, x, vals):
                    if s == 0:
                        ax.scatter([xi], [v], s=34, facecolors="none", edgecolors=INK, linewidths=0.9, zorder=3)
            ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1) if n > 1 else 0, color=INK, marker="o",
                        ms=4, capsize=3, lw=1.2)
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(ticks, fontsize=7)
        ax.set_title(f"pool {pool} pages")
    axes[0].set_ylabel("regenerated tokens, largest / newest")
    note = ("Dots: one sample of 500 conversations. Black: mean +/- 1 sd over the samples shown; n and requests are under "
            "each label. "
            + ("Ring: sample 0 of 'all', which is traces/lmsys_500.csv; the second column leaves it out. " if has_500 else "")
            + "Group sets overlap the 'all' set and each other; samples are disjoint only inside one set. The ratio is not "
              "additive, so a group mean is not a share of the 'all' mean: compare groups only at the same pool. "
              "Dashed line: equal waste. Simulate-only replay, 0.25 requests per step, arrival seed 1 for every sample, "
              "fit-pages 128. One LMSYS shard of six; groups use generic labels; lengths only (GPT-2 tokens, cap 2048).")
    lines = textwrap.wrap(note, int(fig.get_figwidth() * 17))
    fig.text(0.01, 0.005, "\n".join(lines), fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, (0.13 * len(lines) + 0.08) / fig_h, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
