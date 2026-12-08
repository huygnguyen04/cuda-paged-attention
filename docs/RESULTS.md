# Results

This is the material for the report and slides: what was measured, the headline numbers, what they mean, and what they do not show. Exact values for every configuration are in [results_tables.md](results_tables.md), which `scripts/summarize_results.py` generates from `results/`. The method is specified in [DESIGN.md](DESIGN.md) section 5.

## Setup

| | |
|---|---|
| GPU | NVIDIA H200 (132 SMs, 50 MiB L2, nominal 4.8 TB/s), drivers 570 and 590, CUDA 12.1 |
| CPU | Intel Xeon Platinum 8568Y+ (2 sockets x 48 cores, AVX-512), 8 cores requested from HTCondor, threads not pinned |
| Jobs | 4 independent runs of `chtc/jobs/bench.sh`: HTCondor clusters 9257438 (3 runs) and 9260644 (1 run), one at a time |
| Workload | 32 heads, head dimension 128, FP16 K/V/Q, FP32 output; 16-token pages (256 KiB at 32 heads) |
| Timing | warm-up, then 20 repetitions; median per job, then median over jobs; cold caches (each sample reads at least 8x the L2) |

The proposal named one NVIDIA GPU without fixing the model. The A100-80GB was the first choice, but on 12/4 none was open to us on CHTC and the L40 slots were all busy, so every final run used the H200, selected by device name. All GPU numbers come from 4 jobs. One of the first three jobs ran on a host with a different CPU (Xeon Gold 6542Y), so CPU numbers come from the 3 jobs on the Platinum 8568Y+; the fourth run was pinned to that CPU model for this reason.

**Reproducibility.** GPU kernel times differ between jobs by 0.8% in the median (interquartile range 0.3-1.8%); a minority of configurations differ by more, at most 10%. (The empty-launch timing, which does no work, varies by up to 19%.) CPU times differ by 16% in the median and up to 29%, because the CPU benchmark shares a large host with other users' jobs. Treat CPU numbers as accurate to about a quarter.

**Lengths.** `traces/lmsys_500.csv` holds token counts for 500 conversations sampled with seed 759 from one shard of LMSYS-Chat-1M, tokenized with GPT-2. `prompt_len` is the tokens of every message before the final assistant reply and `output_len` the tokens of that reply; totals are capped at 2048 by shortening the reply to at most 2047 tokens and then dropping the oldest prompt tokens (13 conversations). Only lengths are stored. Details: [traces/README.md](../traces/README.md).

## Correctness

Every implementation passes `make test` in every benchmark job: 35 host test groups and 58 GPU test groups (log: `results/logs/make_test_9257438.0.log`).
- Outputs match a float64 reference built from the exact integer data within 2.3e-6 (CPU) and 4.6e-7 (GPU), against a tolerance of 1e-5. FP16 values near 1 are 1e-3 apart, so the tolerance is about 100 times finer than the stored data.
- Q.K dot products from the scalar CPU reference equal the exact integer result, and every CUDA variant's dot products are bit-identical to the scalar CPU's, contiguous and paged. The AVX2 and OpenMP kernels are checked through their outputs; their dot products are exact by the same argument (every partial sum is exact in FP32), but the tests do not compare them directly.
- Padding after the last token is filled with NaN, or with finite values built to win the softmax; neither changes any output.
- Regenerated KV is bit-identical to the original, in different pages.
- The GPU replay produces exactly the simulator's schedule through 116 evictions, and every output matches the reference.

## Plot 1: CPU, OpenMP and CUDA latency vs context

Figures: `plots/fig1_latency_vs_context.png`, `plots/fig1b_omp_scaling.png`. Wall time per decode step, including launch and synchronisation, so CPU and GPU are compared on equal terms.

| Batch 32, context 2048 | Time per step (median of jobs) | Speedup vs 1 CPU thread |
|---|---|---|
| CPU, AVX2, 1 thread | 115 ms (95-120 ms across jobs) | 1x |
| CPU, OpenMP, 8 threads | 14.9 ms (12.2-16.0 ms across jobs and modes) | 7.7x |
| CUDA basic | 1.53 ms | 75x |
| CUDA optimized | 0.31 ms | 375x |

- **OpenMP scales almost linearly** to 8 threads: 7.3-7.7x at context 2048, about 11 GB/s per thread. At this thread count the code is limited by computation, not memory bandwidth. We did not test more than the 8 cores requested.
- **The GPU wins by more as the batch grows.** The best CUDA kernel beats OpenMP by 1.3x for one 128-token request and by 40-50x at batch 32, 2048 tokens (the range reflects the CPU's run-to-run spread).
- **The basic CUDA kernel loses to OpenMP at batch 1** (0.7-0.8x). With one request there are only 32 blocks for 132 SMs, and each basic block is slow: it makes three passes through global memory with 2-byte loads, so it takes 2.2x as long as the optimized kernel on the same grid. Its two extra launches cost only a few microseconds. The optimized kernel on the same 32 blocks beats OpenMP by 1.3-1.8x.
- The scalar reference runs at about 1 GB/s; it is the correctness oracle, not a baseline, and speedups never use it.

## Plot 2: contiguous vs paged, and effective bandwidth

Figures: `plots/fig2_layout_latency.png`, `plots/fig2_layout_bandwidth.png`, `plots/fig2c_paging_overhead.png`.

Effective bandwidth at context 8192 (bytes of K, V, Q and O over kernel time, contiguous layout):

| Batch | Basic | Optimized | Split-K | Read-only kernel |
|---|---|---|---|---|
| 1 | 64 GB/s | 143 GB/s | 1838 GB/s | 3945 GB/s |
| 8 | 413 | 1134 | 2892 | 4445 |
| 32 | 708 | 3646 | 3092 | 4563 |
| 64 | 796 | 3683 | 3130 | 4583 |

- **The optimized kernel reaches 80% of the read-only kernel** and 76% of nominal peak at batch 32-64: 4.6-5.1x the basic kernel (2.2x at batch 1). It differs from the basic kernel in four ways at once (16-byte coalesced loads, Q in shared memory, warp-shuffle reductions, single-pass online softmax). We did not measure them separately, so we cannot say how much each contributes.
- **Paging costs almost nothing in kernel time.** For equal-length batches at contexts of 256 and above, paged ordered vs contiguous is 0.984-1.005 (basic, optimized). At context 128 the paged optimized kernel is 4-6% faster, which we have not explained.
- **Fragmentation costs about 1% or less.** Shuffled pages, which model a fragmented pool spread over at least 4 GiB, are slower than ordered pages by a small but repeatable amount: about 0.4% for the basic and optimized kernels and 1% for split-K, at most 2.2%. Each page holds 4 KiB per head contiguously, which is many full 128-byte transactions, so scattering pages costs little. We expect much smaller pages (1-2 tokens) to show a larger effect, but only 16-token pages were measured.
- **The host side of paging, the block-table upload,** takes 6-10 µs per step when measured alone. About 6 µs of that is the fixed cost of any enqueue-and-synchronise (an empty kernel launch costs 6.0-6.6 µs the same way); the table size adds at most 4 µs. This is an upper bound, because a real step can queue the copy ahead of the kernel without a separate synchronise. It is a quarter of a 25 µs step at batch 1, context 128, and negligible next to a 2.3 ms kernel at batch 64, context 8192.
- **Split-K runs 9% faster on paged memory** than on contiguous (median ratio 0.906, as low as 0.66). The most likely cause is occupancy, not paging: the contiguous split-K chunk kernel compiled to 68 registers per thread and fits 7 blocks per SM (924 on the H200), while the paged one compiled to 63 registers and fits 8 (1056). The ratio tracks the grid size: 0.94-1.00 below 924 blocks, 0.65-0.68 for the three 1024-block configurations (one wave on paged, two on contiguous), 0.77-0.83 at 2048 blocks, and about 7/8 for larger grids. This is an artefact of how this kernel compiled, not a property of paging; we did not confirm it by forcing equal register counts. The same ratio holds at contexts 1040 and 2064, so it is not a power-of-two effect.
- With mixed LMSYS lengths, paged is also slightly faster (ratios 0.83-1.00): the basic kernel by 5-7%, split-K by 1-17% depending on chunk size and batch, the optimized kernel by under 2%.

## Plot 3: KV-page use and eviction

Figures: `plots/fig3_pages_<trace>.png`, `plots/fig3_evictions_<trace>.png` for `lmsys_500`, `synthetic_uniform`, `synthetic_mixed`.

The LMSYS trace has 500 requests (median 334 tokens, 95th percentile 1693) arriving at 0.25 per step. With an unlimited pool, its peak is 2225 pages (556 MiB) and it finishes in 2780 steps.

| LMSYS, pool | Evictions (newest / largest) | Tokens regenerated (newest / largest) | Steps (newest / largest) |
|---|---|---|---|
| 128 pages (32 MiB) | 321 / 170 | 104,611 / 178,712 | 38,061 / 43,306 |
| 512 pages | 349 / 111 | 105,893 / 195,220 | 8,085 / 8,545 |
| 1024 pages | 234 / 101 | 84,141 / 189,142 | 4,179 / 4,283 |
| 2048 pages | 31 / 11 | 10,080 / 19,750 | 2,780 / 2,780 |
| 4096 pages | 0 / 0 | 0 / 0 | 2,780 / 2,780 |

- **Evict-largest evicts less often but wastes more work.** On the LMSYS trace it evicts a third to half as often as evict-newest, but each victim holds a long context, so it regenerates 1.7-2.2x as many tokens. On `synthetic_mixed`, where a minority of requests are very long, it regenerates 2.7-5.8x as many. On `synthetic_uniform`, where all requests are about the same size, the policies are close (1.0-1.8x the regenerated tokens, similar eviction counts; at 1024 pages evict-largest even evicts slightly more often). Counting evictions alone, the TA's concern, would rank the policies the wrong way.
- **Evict-newest also finishes sooner on the LMSYS trace,** in 2-12% fewer steps at 128-1024 pages. No progress is lost under either policy; the difference is pool utilisation. Evicting the largest request frees many pages at once. The victim goes back into the waiting queue at its original (arrival, id) position (`Scheduler::insert_waiting`). Because running requests were admitted first-come-first-served, it has usually arrived earlier than everything still waiting, so it typically becomes the queue head again (inferred, not measured), and a long request at the head blocks admission until enough pages are free. At 128 pages the pool is 69% full on average under evict-largest and 79% under evict-newest. On the synthetic traces the difference is within 4%, and once goes the other way (`synthetic_mixed`, 1200 pages).
- **Memory pressure ends quickly:** at 2048 pages, just below the 2225-page peak, few requests are evicted and completion time equals the unlimited case.
- **Eviction at admission** (an ablation, evict-largest): 932 instead of 111 evictions at 512 pages, and 4.5x the regenerated tokens, for 4% fewer steps. That is a bad trade once regeneration has a cost.
- **Shuffled page placement does not change the schedule** (identical counts) and changes replay attention time by under 1%.
- **On the GPU,** a whole LMSYS replay at 512 pages takes about 1.0 s of wall time: 0.43 s in attention kernels, 0.22 s in per-step host uploads and synchronisation (block table, lengths, chunk table: 26-28 µs per step), 0.21 s writing synthetic KV, and the rest in event and stream overhead. At 128 pages, batches are so small (about 3 requests) that the upload phase (1.0-1.2 s) takes longer than the attention kernels (0.7-0.8 s).

**Caution:** completion time in steps charges nothing for regeneration. Rewriting 2000 tokens of KV costs one step, which is far cheaper than real prefill, and in this benchmark it is only a synthetic hash write (`gen_ms`). Always read steps next to regenerated tokens.

## Demo

`bash chtc/submit.sh demo` replays `traces/demo.csv` (24 requests) in a 60-page pool under both policies on a GPU, then redraws the plots in a Python container. A test run on 12/4 finished both steps; its GPU log is in `results/logs/demo_20261204-220944.log`. Evict-newest evicted 6 times and regenerated 1156 tokens in 287 steps; evict-largest evicted 5 times and regenerated 1439 tokens in 315 steps. An excerpt:

```
      step 15: admit request 5: prompt 239 tokens, output 56, 15 pages
      step 42: evict request 5: cache of 17 pages, 266 tokens to regenerate
step     42  running    5  waiting     2  pages     44/60      73.3%      11.0 MiB  admit   0  readmit   0
      step 46: readmit request 5: regenerate 266 tokens, 17 pages
```

## TA feedback

| Feedback | Where it is answered |
|---|---|
| Measure SM utilisation | Hardware counters are blocked on CHTC: `ncu` fails with `ERR_NVGPUCTRPERM` (`results/logs/ncu_smoke_9256940.log`). We report theoretical occupancy and grid size instead (`plots/fig5_occupancy.png`, tables section 5). The optimized kernel holds 8 blocks (50% of warp slots) per SM, so 1056 blocks fill the H200. At batch 1 it launches 32, about 3% of that, which is why it reaches only 143 GB/s. |
| Split long requests across blocks | Split-K, `plots/fig4_splitk.png` (contiguous layout). Up to 12.8x faster for one 8192-token request, 2.6x at batch 8. With 32-64 equal-length requests the GPU is already full and split-K is slower: speed ratio 0.86-0.93 on paged memory and 0.58-0.85 on contiguous, because it adds a second launch and a combine pass (and, on contiguous, fits fewer blocks per SM). With mixed LMSYS lengths it is 1.5-2.8x faster even at batch 32-64, because uneven lengths otherwise leave SMs idle while the longest requests finish. |
| Count tokens regenerated after eviction | `regen_tokens` per step and per run; plot 3 and the table above. |
| Fragmented pages may cost memory transactions | Ordered vs shuffled placement in plot 2: a cost of about 1% or less at 16-token pages. |
| Variable-length decode is tricky | One launch handles mixed lengths through a chunk table sorted longest first; the `mixed` benchmark mode uses LMSYS lengths. |
| Synthetic KV is not a real request | Agreed; see limitations. Lengths come from real conversations; values and arrivals are synthetic. |

## Where an optimization did not help

- **Split-K at large, uniform batches:** speed ratio 0.86-0.93 on paged memory, 0.58-0.85 on contiguous.
- **Split-K at short contexts:** at 128 tokens (one chunk per head) its speed relative to the optimized kernel is 0.58-0.88 at every batch size (`results_tables.md` section 4, where above 1 means split-K is faster).
- **Split-K chunk size** changes equal-length results by under 17%; at mixed lengths it matters a lot for one request (4.3x faster than the optimized kernel at chunk 64, 1.05x at chunk 512).
- **The optimized kernel at batch 1:** 2.2x the basic kernel but only 4% of the read-only kernel's bandwidth, because 32 blocks cannot fill 132 SMs; only split-K fixes that.
- **The basic CUDA kernel at batch 1** is slower than 8 CPU threads.
- **Fragmentation-aware placement** is not worth building at this page size: shuffled pages cost about 1%.
- **Evict-largest:** fewer evictions on LMSYS, but 1.0-5.8x the regenerated tokens and more steps on the LMSYS trace.
- **Eviction at admission** reduces steps slightly but multiplies wasted work.

## Limitations

- **Synthetic data.** K/V values come from a hash, so attention weights do not resemble a trained model's. This does not affect memory traffic or timing, which depend only on lengths, but no claim about model quality follows.
- **One layer, no model.** No prefill, MLP, sampling or multi-layer KV. A real step multiplies attention time by the number of layers and adds everything else.
- **Regeneration is not prefill.** Evicted KV is rewritten by a cheap kernel and costs no scheduler steps, so the replay understates the price of eviction. Regenerated tokens are the fair measure.
- **Not a serving system.** First-come-first-served admission, two simple policies, one GPU, no swapping to host memory.
- **One GPU model.** H200 only. Absolute bandwidth and the CPU/GPU ratio would differ elsewhere, and so would the batch size at which split-K stops helping, which depends on the SM count and on how many blocks fit per SM (1056 here).
- **One schedule per eviction result.** One arrival seed and one arrival rate (0.25 per step). The jobs replay the same deterministic schedule, so policy differences have no error bars, and eviction counts are not monotonic in pool size.
- **One page size and head count** (16 tokens, 32 heads); the fragmentation result may not hold for much smaller pages.
- **No ablation** of the four optimizations in the optimized kernel.
- **Kernel-only GPU timing.** Q, block tables and lengths are on the device before timing starts; copying Q and O between host and device is not included.
- **No hardware counters.** Occupancy is theoretical, and the occupancy explanation of split-K's paged advantage is not confirmed with counters or a register-limited rebuild.
- **CPU baseline.** 8 unpinned cores with AVX2 on a shared 96-core AVX-512 host; a full socket would narrow the CPU/GPU gap, and CPU times vary by up to 29% between jobs.

## Figures

| File | Shows |
|---|---|
| `fig1_latency_vs_context.png` | Plot 1: wall time vs context for CPU, OpenMP and CUDA, per batch size |
| `fig1b_omp_scaling.png` | OpenMP speedup vs threads |
| `fig2_layout_latency.png`, `fig2_layout_bandwidth.png` | Plot 2: contiguous vs paged (ordered, shuffled) per kernel |
| `fig2c_paging_overhead.png` | Paged/contiguous kernel-time ratio, and block-table upload time |
| `fig3_pages_<trace>.png` | Plot 3: pages in use over time, both policies, four pool sizes |
| `fig3_evictions_<trace>.png` | Plot 3: evictions, regenerated tokens and steps vs pool size |
| `fig4_splitk.png` | Split-K vs optimized (contiguous layout), by context and by chunk size |
| `fig5_occupancy.png` | Theoretical occupancy (with registers per thread) and grid size |
