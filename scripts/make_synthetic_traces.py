#!/usr/bin/env python3
"""Write the hand-made and synthetic request traces into traces/.

Every trace has the columns id,arrival,prompt_len,output_len. Arrivals are in scheduler
steps. The generator is seeded, so running it again gives byte-identical files.

    hand_basic.csv         the worked example of docs/DESIGN.md (pool of 5 pages)
    synthetic_uniform.csv  200 similar requests, Poisson arrivals
    synthetic_mixed.csv    200 requests, mostly short, a minority very long
    demo.csv               24 requests that fill a small pool, for the live demo

Total context (prompt_len + output_len) never exceeds 2048 tokens.
"""
import argparse
import os

import numpy as np

SEED = 759
MAX_CONTEXT = 2048


def poisson_arrivals(rng, n, rate):
    """Integer arrival steps of a Poisson process with `rate` requests per step."""
    gaps = rng.exponential(1.0 / rate, size=n)
    return np.floor(np.cumsum(gaps)).astype(int)


def write_trace(path, header, arrival, prompt, output):
    assert (np.asarray(prompt) >= 1).all() and (np.asarray(output) >= 1).all()
    assert (np.asarray(prompt) + np.asarray(output) <= MAX_CONTEXT).all()
    with open(path, "w", newline="\n") as f:
        for line in header:
            f.write(f"# {line}\n")
        f.write("id,arrival,prompt_len,output_len\n")
        for i, (a, p, o) in enumerate(zip(arrival, prompt, output)):
            f.write(f"{i},{a},{p},{o}\n")


def hand_basic(out):
    # A, B, C from the DESIGN.md example: with 5 pages, A needs a page at step 1.
    write_trace(os.path.join(out, "hand_basic.csv"),
                ["Worked example of docs/DESIGN.md section 4. Use a pool of 5 pages.",
                 "ids 0, 1, 2 are requests A, B, C. All arrive at step 0."],
                [0, 0, 0], [15, 33, 10], [3, 3, 3])


def uniform(out, rng):
    n = 200
    prompt = rng.integers(192, 321, size=n)   # about 256 tokens
    output = rng.integers(96, 161, size=n)    # about 128 tokens
    arrival = poisson_arrivals(rng, n, rate=0.5)
    write_trace(os.path.join(out, "synthetic_uniform.csv"),
                [f"Synthetic, seed={SEED}: 200 similar requests, prompt 192-320, output 96-160 tokens.",
                 "Poisson arrivals at 0.5 requests per step, so about 64 requests overlap (peak demand about 1700 pages).",
                 "Pool sizes of 256 to 2048 pages range from heavy pressure to none."],
                arrival, prompt, output)


def mixed(out, rng):
    n = 200
    is_long = rng.random(n) < 0.15
    prompt = np.where(is_long, rng.integers(800, 1501, size=n), rng.integers(16, 257, size=n))
    output = np.where(is_long, rng.integers(300, 501, size=n), rng.integers(16, 129, size=n))
    arrival = poisson_arrivals(rng, n, rate=0.4)
    write_trace(os.path.join(out, "synthetic_mixed.csv"),
                [f"Synthetic, seed={SEED}: 200 requests, 85% short (prompt 16-256, output 16-128)",
                 "and 15% long (prompt 800-1500, output 300-500). Poisson arrivals at 0.4 per step.",
                 "A long request holds up to 125 pages, so evict-largest and evict-newest pick different victims.",
                 "Pool sizes of 400 to 2000 pages show the difference."],
                arrival, prompt, output)


def demo(out, rng):
    n = 24
    prompt = rng.integers(24, 161, size=n)
    output = rng.integers(30, 91, size=n)
    # a few big requests so that a small pool overflows and the largest cache is a clear victim
    big = rng.choice(n, size=4, replace=False)
    prompt[big] = rng.integers(200, 301, size=4)
    arrival = poisson_arrivals(rng, n, rate=0.25)
    write_trace(os.path.join(out, "demo.csv"),
                [f"Demo trace, seed={SEED}: 24 requests, 4 of them large (prompt 200-300).",
                 "Recommended pool: --pool-pages 60. Both policies then evict about 5 times in about 300 steps."],
                arrival, prompt, output)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--outdir", default="traces")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    hand_basic(args.outdir)
    # one generator per trace, so changing one trace never changes another
    uniform(args.outdir, np.random.default_rng([SEED, 1]))
    mixed(args.outdir, np.random.default_rng([SEED, 2]))
    demo(args.outdir, np.random.default_rng([SEED, 3]))


if __name__ == "__main__":
    main()
