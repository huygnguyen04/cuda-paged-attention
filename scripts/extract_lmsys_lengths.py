#!/usr/bin/env python3
"""Extract a length-only request trace from a local LMSYS-Chat-1M parquet shard.

Writes token counts only: no text, conversation IDs or model names. The dataset's license
does not allow redistribution, so the parquet file must stay out of the repository.

    prompt_len = tokens of every message before the final assistant reply
    output_len = tokens of the final assistant reply

Each message is tokenized separately and no chat-template tokens are added. If the total
exceeds the context cap, output_len is limited to cap - 1 first, and then the oldest prompt
tokens are dropped. Conversations without a final assistant reply, or with an empty prompt
or reply, are skipped and replaced by the next one in the seeded order.
"""
import argparse
import glob
import os

import numpy as np
import pyarrow.parquet as pq
import tiktoken


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parquet", nargs="+", help="parquet file(s) or globs")
    ap.add_argument("-o", "--output", default="traces/lmsys_500.csv")
    ap.add_argument("-n", "--samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=759)
    ap.add_argument("--cap", type=int, default=2048, help="maximum prompt_len + output_len")
    ap.add_argument("--tokenizer", default="gpt2", help="tiktoken encoding name")
    ap.add_argument("--shard-name", default="train-00000-of-00006",
                    help="original name of the source shard, recorded in the header")
    args = ap.parse_args()

    files = sorted(f for pattern in args.parquet for f in glob.glob(pattern))
    if not files:
        ap.error("no parquet files found")
    tables = [pq.read_table(f, columns=["conversation"]) for f in files]
    sizes = [t.num_rows for t in tables]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    total = int(starts[-1])
    enc = tiktoken.get_encoding(args.tokenizer)

    def count(text):
        return len(enc.encode(text or "", disallowed_special=()))

    rows, skipped, capped = [], 0, 0
    for idx in np.random.default_rng(args.seed).permutation(total):
        if len(rows) == args.samples:
            break
        f = int(np.searchsorted(starts, idx, side="right") - 1)
        conv = tables[f]["conversation"][int(idx - starts[f])].as_py()
        if len(conv) < 2 or conv[-1]["role"] != "assistant":
            skipped += 1
            continue
        prompt = sum(count(m["content"]) for m in conv[:-1])
        output = count(conv[-1]["content"])
        if prompt < 1 or output < 1:
            skipped += 1
            continue
        if prompt + output > args.cap:
            capped += 1
            output = min(output, args.cap - 1)
            prompt = min(prompt, args.cap - output)
        turns = sum(m["role"] == "user" for m in conv)
        rows.append((len(rows), prompt, output, turns))
    if len(rows) < args.samples:
        raise SystemExit(f"only {len(rows)} usable conversations")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="\n") as out:
        out.write("# source=LMSYS-Chat-1M (token lengths only, no text)\n")
        out.write(f"# shard={args.shard_name} conversations={total}\n")
        out.write(f"# tokenizer=tiktoken:{args.tokenizer} seed={args.seed} cap={args.cap}\n")
        out.write(f"# samples={len(rows)} skipped={skipped} capped={capped}\n")
        out.write("id,prompt_len,output_len,turns\n")
        out.writelines("%d,%d,%d,%d\n" % r for r in rows)

    a = np.array(rows)
    for name, col in (("prompt_len", a[:, 1]), ("output_len", a[:, 2]), ("total", a[:, 1] + a[:, 2])):
        p = np.percentile(col, [25, 50, 75, 95])
        print(f"{name:10s} mean {col.mean():7.1f}  p25 {p[0]:.0f}  p50 {p[1]:.0f}  p75 {p[2]:.0f}  p95 {p[3]:.0f}  max {col.max()}")
    print(f"wrote {args.output}: {len(rows)} requests, {skipped} skipped, {capped} capped")


if __name__ == "__main__":
    main()
