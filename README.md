# CUDA Paged Attention

**Keep or Evict? CUDA Paged KV-Cache Attention under GPU Memory Pressure**
ECE 759: High Performance Computing, Fall 2026. Team: Huy Nguyen, Tan Bui, Tuan Tai Nguyen, Tu Pham.

> **Note on the commit history.** Only Huy and Tan had CHTC accounts, so all four of us worked together on their two laptops. We tested changes locally and on CHTC and pushed only once everything built and passed, to avoid breaking the shared repo. The commits therefore appear under two names and late in the project, but all four members contributed equally and regularly from November on. Sorry for any inconvenience.

A single-layer benchmark of LLM decode attention with a paged KV cache. Each running request adds one query token per step and attends over its cached keys and values. We compare a sequential CPU reference, an OpenMP version and three CUDA kernels; measure what paging costs against a contiguous layout; and replay request traces derived from LMSYS-Chat-1M in a fixed GPU memory pool, where two eviction policies decide which request loses its cache.

This is a measurement tool, not a serving system: the K/V values are synthetic, there is one layer, and there is no model.

## Results at a glance

Measured on an NVIDIA H200 in 4 independent jobs (GPU kernel times typically differ by under 1% between jobs; CPU times by up to 29%, on a shared host). Full tables: [docs/results_tables.md](docs/results_tables.md). Interpretation and limitations: [docs/RESULTS.md](docs/RESULTS.md).

- **CPU vs GPU:** at batch 32 and 2048 tokens, one decode step takes 115 ms on one CPU core (AVX2), 12-16 ms with 8 OpenMP threads, and 0.31 ms with the optimized CUDA kernel: 40-50x faster than OpenMP.
- **Kernel optimization:** the optimized kernel reaches 3.6-3.7 TB/s at batch 32-64, 80% of what a pure read kernel achieves and 76% of the nominal 4.8 TB/s, against 0.7-0.8 TB/s for the basic kernel.
- **Split-K:** up to 12.8x faster for a single 8192-token request. When 32 or more equal-length requests already fill the GPU it is slower: speed ratio 0.86-0.93 against the optimized kernel on the paged layout, 0.58-0.85 on the contiguous one. With mixed LMSYS lengths it is 1.5-2.8x faster even at batch 32-64.
- **Cost of paging:** for the basic and optimized kernels, kernel time is within about 1.5% of contiguous on equal-length batches, and shuffled (fragmented) pages cost about 1% or less. Measured alone, the per-step block-table upload takes 6-10 µs.
- **Eviction (LMSYS trace, 128-1024 pages):** evict-largest evicts a third to half as often as evict-newest but regenerates 1.7-2.2x as many tokens.
- **Not measured:** Nsight Compute could not run on CHTC (no access to GPU performance counters), so occupancy is theoretical.

## Stretch work

Extended experiments done after the baseline live on the [`stretch` branch](https://github.com/huygnguyen04/cuda-paged-attention/tree/stretch), with the full write-up in [docs/STRETCH.md](https://github.com/huygnguyen04/cuda-paged-attention/blob/stretch/docs/STRETCH.md), results in `results/stretch/` and figures in `plots/stretch/` on that branch. The baseline results above are unchanged; the final report summarizes this work in its Extended Experiments section.

- **Split-K occupancy test (H200):** with every kernel capped at 56 registers, both layouts fit 9 split-K blocks per SM, and split-K's paged/contiguous time ratio moves from a median of 0.905 to 0.989. Most of the paged advantage is consistent with occupancy, though the cap also changes code generation.
- **Kernel-selection rule:** a rule that sees only lengths, heads and block capacity picks a kernel within 1.14x (contiguous) and 1.21x (paged) of the best on held-out shapes; the optimized kernel alone is 2.85x in the median. It is scored offline, not built into the replay.
- **Seven victim rules (simulation, 10 arrival seeds):** evict-smallest regenerates the fewest tokens in every setting that evicts (0.43-0.72x of evict-newest on LMSYS), at the cost of evicting some requests many more times.
- **Admission reserve (simulation):** keeping 1% of the pool free when admitting cuts regenerated tokens by 15-48% while steps change by -1.2% to +0.9%.
- **Robustness:** evict-newest stays ahead of evict-largest on LMSYS at any price for regeneration, and over 19 further 500-conversation samples evict-largest regenerates 2.1-2.2x as many tokens on average, more in every sample.
- **Page size:** 16-token pages leave 1.3% of allocated slots empty on LMSYS, against 5.3% at 64 tokens and 10.3% at 128.

## Layout

| Path | Contents |
|---|---|
| `include/` | Shared headers: constants, data generator, KV layouts, interfaces |
| `src/` | CPU attention, CUDA kernels, allocator, scheduler, trace loader, replay driver |
| `tests/` | `test_cpu` (host) and `test_gpu` (CUDA) correctness tests |
| `bench/` | `bench_cpu` and `bench_gpu` |
| `traces/` | Request traces: LMSYS lengths, synthetic, hand-worked, demo ([traces/README.md](traces/README.md)) |
| `scripts/` | LMSYS extraction, synthetic traces, plots, result tables, system report |
| `chtc/` | HTCondor submit files and job scripts |
| `results/`, `plots/` | Summary CSVs from the final runs, and the figures |
| `docs/` | [DESIGN.md](docs/DESIGN.md) (the specification), [RESULTS.md](docs/RESULTS.md), [results_tables.md](docs/results_tables.md) |

## Build and test

Needs a C++17 compiler with OpenMP and AVX2, and CUDA 12.1 or newer for the GPU parts. There is no CMake; the Makefile builds native code for sm_80, sm_89 and sm_90.

```
make            # everything (needs nvcc)
make cpu        # host-only programs: test_cpu, bench_cpu, replay_sim
make test       # runs test_cpu and test_gpu; exits non-zero on any failure
```

The tests compare every implementation with a float64 reference built from the exact integer data, with a tolerance of 1e-5 (about 100x finer than FP16 resolution), and check that dot products are bit-identical across implementations. They also cover the allocator, the scheduler (hand-worked traces and 3000 random traces per policy), bit-exact regeneration after eviction, and GPU vs simulated replay.

## Run

```
build/replay --trace traces/demo.csv --policy newest --pool-pages 60 --log-every 25
build/replay_sim --trace traces/lmsys_500.csv --rate 0.25 --policy largest --pool-pages 512 --executor sim
build/bench_gpu --mode all --trace traces/lmsys_500.csv --csv out.csv --occupancy-csv occ.csv
build/bench_cpu --mode all --threads 8 --csv cpu.csv
```

Every program prints its options with `--help`; [DESIGN.md](docs/DESIGN.md) section 7 lists them. Plots and tables come from the CSVs in `results/`:

```
python scripts/plot_results.py --results results --plots plots
python scripts/summarize_results.py --results results --out docs/results_tables.md
```

(`pip install numpy pandas matplotlib` first; the AP's Python has none of them.)

## CHTC

All builds, tests and benchmarks run in HTCondor jobs in the `nvidia/cuda:12.1.1-devel-ubuntu22.04` container. From the access point, in this source tree:

```
bash chtc/submit.sh test     # build and run all tests on a GPU
bash chtc/submit.sh bench    # final benchmarks on H200 (3 runs by default, NRUNS; the results use 4), plus the eviction replay sweep
bash chtc/submit.sh demo     # the demo (below)
```

`submit.sh` copies the tree into `~/cpa-jobs/<experiment>-<date>/` and submits from there, because CHTC only accepts submissions from `/home`. Outputs come back to that directory as `out_<n>/`. Copy the summary CSVs into `results/` (and one job's `steps/` into `results/steps/`) before plotting.

## Demo

```
bash chtc/submit.sh demo
```

A two-step HTCondor DAG. On a GPU, it replays `traces/demo.csv` (24 requests) in a 60-page (15 MiB) pool under both policies, printing every admission, eviction and readmission with pool use. Then, in a `python:3.11-slim` container, it redraws every figure from `results/` plus the demo replay. The log is `out_gpu/run.log` and the figures are in `out_plot/plots/`.

## Data

`traces/lmsys_500.csv` holds token lengths only (no text, IDs or model names) for 500 conversations sampled with seed 759 from one shard of [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), tokenized with GPT-2 (`tiktoken`). The dataset's license does not allow redistribution, so the parquet file is not in this repository; `scripts/extract_lmsys_lengths.py` regenerates the CSV from a local copy.

## Acknowledgements

vLLM's PagedAttention (SOSP 2023) motivated the design; all code here is our own.
