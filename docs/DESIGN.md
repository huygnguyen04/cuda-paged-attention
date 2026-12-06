# Design

This document is the contract between modules. The headers in `include/` define the interfaces; this file defines what they mean.

## 1. Problem and data

One decode step of single-layer attention. Each running request (a *slot*) has one new query token per head and attends over its `n` cached tokens:

```
dot_i   = sum_d q[d] * k_i[d]          d = 0..127
score_i = dot_i * kScoreScale          one FP32 multiply by 1/sqrt(128); do not divide
w       = softmax(score)
out     = sum_i w_i * v_i              (FP32, 128 values per head)
```

Q, K and V are stored in FP16. Accumulation and softmax are in FP32. Head dimension is 128 and the default is 32 heads, so one token holds 16 KiB of K and V.

Values come from `include/kvgen.h`, a counter-based hash of (seed, tensor, request, token, head, dim). They are small integers over a power of two. That gives two properties the tests rely on:

- A value does not depend on where it is stored, so evicted KV can be regenerated bit for bit into different pages.
- Every partial dot product is exact in FP32, so all implementations must produce **bit-identical** dot products whatever their summation order.

The query for a step that attends over `n` tokens uses token index `n` as its key (`tok = n`).

The tensors are synthetic. They exercise the same memory traffic as real attention, but the weights are not those of a trained model.

## 2. Layouts

| | Contiguous | Paged |
|---|---|---|
| Storage | one buffer per slot, `[K\|V][head][capacity][128]` | shared pool of pages, `[K\|V][head][16 tokens][128]` |
| Address of a 16-token run | computed | one block-table lookup, then computed |
| Page size at 32 heads | n/a | 256 KiB |

Storage is organised in **runs** of 16 tokens (4 KiB of K or V for one head), and `run_ptr(slot, kv, head, page)` returns the start of a run. The optimized and split-K kernel (`chunk_kernel`), `basic_values` and the CPU AVX2 path call it once per run; the simpler `basic_scores` kernel and the scalar CPU reference call it once per token. The math is the same template for both layouts. Kernels visit only runs `r < ceil(n / 16)`. The last run may be partly filled, and memory at or beyond token `n` may hold anything, including NaN. Exclude those tokens with a select, both in the maximum and in the sums (`w = valid ? exp(score - m) : 0`, and an invalid V is never multiplied). Do not use a sentinel score. The tests fill padding with FP16 NaN (`0x7e00`).

`Placement::Ordered` hands out the lowest free pages. `Placement::Shuffled` starts from a seeded random permutation, which models a fragmented pool.

## 3. Attention implementations

| Name in results | What it is |
|---|---|
| `cpu_scalar` | Plain C++, two passes. Correctness reference. |
| `cpu_avx2` | AVX2/FMA/F16C, one thread. Sequential timing baseline. |
| `omp` | The same AVX2 code with OpenMP. |
| `cuda_basic` | One block per (slot, head). Pass 1 writes scores to global scratch; then softmax; pass 2 sums V. Straightforward use of threads, no warp tricks. |
| `cuda_opt` | One block per (slot, head), 128 threads. Each warp owns whole runs (`run % 4`). 16-byte loads, Q converted once into shared memory, warp-shuffle reductions, online softmax updated once per run, warps merged at the end. |
| `cuda_splitk` | `cuda_opt` on chunks of each sequence, then a combine kernel. |

**Online softmax.** A partial result is `(m, s, o[128])`: the maximum score so far, the sum of `exp(score - m)`, and the unnormalized weighted sum of V under the same `m`. To merge partials a and b: `m = max(ma, mb)`, then scale each `s` and `o` by `exp(ma - m)` or `exp(mb - m)` and add. Start with `m = -FLT_MAX, s = 0, o = 0`, not `-inf`, so merging two empty partials is finite. Do not compile with fast-math.

**Split-K.** The chunk table holds `{slot, first_page, ntokens}`. The grid is chunks x heads. Chunk length is a multiple of 64 tokens so the four warps stay balanced (default 128). Longest sequences first. Chunk partials stay unnormalized in global scratch, and the combine kernel merges them. Batches with different lengths go through one launch.

## 4. Pages, steps and eviction

Pages are managed on the CPU by `PageAllocator`. A running request that holds `c` cached tokens has exactly `ceil(c / 16)` pages after each step.

Arrivals are in units of scheduler steps, so a schedule does not depend on measured latency and the simulate-only replay matches the GPU replay exactly.

Each step does the following, in this order:

1. **Arrive.** Requests with `arrival <= step` join the waiting queue, ordered by (arrival, id). If nothing is running or waiting, the step counter jumps to the next arrival.
2. **Grow.** In admission order, every running request needs room for one more token. It needs a new page when `cached % 16 == 0`. If no page is free, evict one victim at a time until one is. The requester itself may be the victim; it then leaves the batch. A victim that already grew in this step gives that page back too.
3. **Admit.** Skipped if step 2 evicted anything. Take the head of the waiting queue while `running < max_running` and `free - ceil((len + 1) / 16) >= W` pages, where `len = prompt + generated` and `W` is the admission watermark (below, 0 by default). Stop at the first request that does not fit; do not skip ahead.
4. **Run.** Write KV for admitted requests, tokens `[0, len)`, and the new token for every batched request. Then run attention over `len + 1` tokens for the whole batch.
5. **Retire.** Every batched request has now generated one more token. Those that reached `output_len` finish and free their pages.

Counts are reported after step 4 and before step 5.

**Victims.** `--policy` selects the rule. A victim is chosen among the running requests (the requester included); readmission renews a request's admission order. `pages` is the number of pages held now, `remaining = output_len - generated` at the start of the step. "Newest on ties" means the latest admission; admission order is unique, so every rule is a strict order except `random`.

| `--policy` | Victim |
|---|---|
| `newest` | latest admission (default) |
| `largest` | most pages, newest on ties |
| `oldest` | earliest admission |
| `smallest` | fewest pages, newest on ties |
| `random` | candidate number `mix64(mix64(mix64(S) + step) + E) mod C`, counting candidates in admission order, where `S` is `--policy-seed`, `step` is the step being planned, `E` the evictions made so far in the run (all steps) and `C` the number of candidates. `mix64` is from `include/kvgen.h`. |
| `maxrem`, `minrem` | oracle bounds: most / least remaining output tokens, newest on ties. They read the true `output_len`, which a real server does not know. |

`--policy-seed` (default 1) is separate from `--page-seed`, so changing page placement never changes the schedule.

**Admission watermark (`--watermark F`, default 0).** `W = ceil(F * pool_pages)` (computed as `ceil(F * pool - 1e-9)` so that `0.07 * 100` gives 7, not 8). A waiting request is admitted only if `free_pages - pages_needed >= W`, the same check as vLLM v0.6 `BlockSpaceManager` (default watermark 0.01 of all blocks, tested at allocation), except that vLLM rounds `F * pool` down and this code rounds it up (at `F = 0.01` and 512 pages, W = 6 here and 5 in vLLM). The request filter (`--fit-pages`) ignores the watermark, so a watermark sweep replays the same requests at every `F`; a pool that cannot hold its largest request plus `W` is refused. Growth of running requests ignores it, and with `evict_on_admit` the head must free `pages_needed + W`. `F` must satisfy `0 <= F < 1`; `F = 0` is exactly the behaviour without the option.

**What eviction costs.** All of the victim's pages are freed. It keeps its generated-token count and returns to the waiting queue at its (arrival, id) position. On readmission all `len` tokens are written again and counted in `regen_tokens`. Tokens written on a first admission are `prefill_tokens`.

**Termination.** The scheduler refuses a trace containing a request that cannot fit alone (`ceil((prompt + output) / 16) + W > pool`). The replay program removes such requests first with `drop_oversized`, using `--fit-pages`, the smallest pool of a sweep, so every pool size replays the same requests. The filter ignores the watermark, so every `F` replays the same requests; with `W > 0`, a request needing more than `pool - W` pages makes the scheduler refuse the run rather than being dropped. For a watermark sweep, choose `--fit-pages` no larger than `pool - ceil(F * pool)` for the smallest pool and largest `F`; larger pools then admit every remaining request, because `pool - ceil(F * pool)` does not shrink as the pool grows. An unlimited pool (`--pool-pages 0`) is enlarged until it also leaves room for `W`. The number removed is reported as `rejected`. Eviction completes before the run phase, so at least one request advances in every step with work pending, and generated tokens are never lost. The replay therefore always ends. A single request can still be evicted many times.

**Eviction at admission (`evict_on_admit`, default off).** Suppose step 2 evicted nothing, `running < max_running`, and the queue head H needs more pages than are free. Let C be the running requests whose (arrival, id) is greater than H's. If the free pages plus all pages held by C cover the need, evict from C by the policy, one at a time, until H fits; then admit H and stop admitting for this step. Otherwise evict nothing. Victims leave the batch and give back any page grown in this step. It never evicts to free a `max_running` place. Letting H evict anyone can livelock, with two requests evicting each other for ever. This is an ablation, not the default. In practice it only changes evict-largest: in 3,000 random traces and every committed sweep, evict-newest gave identical schedules with it on and off. The likely reason is that under first-come-first-served admission with evict-newest, the queue head arrived later than every running request, so C is empty (inferred from those runs, not proven).

### Hand-worked example

Pool of 5 pages. Three requests arrive at step 0 with output length 3 and prompts A = 15, B = 33, C = 10.

| Step | Evict-newest | Used | Evict-largest | Used |
|---|---|---|---|---|
| 0 | admit A (1 page), B (3), C (1) | 5 | same | 5 |
| 1 | A needs a page, evict **C** (1 page, 11 tokens) | 5 | evict **B** (3 pages, 34 tokens) | 3 |
| 2 | C needs 1 page, 0 free; A and B finish | 5 | B needs 3 pages, 2 free; A and C finish | 3 |
| 3 | readmit C, regenerate 11 tokens | 1 | readmit B, regenerate 34 tokens | 3 |
| 4 | C finishes | 1 | B finishes | 3 |

Both policies take 5 steps and evict once, but regenerate 11 tokens against 34.

The same trace under evict-largest with `evict_on_admit` on takes 4 steps, evicts twice and regenerates 46 tokens:

| Step | What happens | Used |
|---|---|---|
| 0 | admit A, B, C | 5 |
| 1 | A needs a page, evict B (34 tokens). Step 2 evicted, so no admission | 3 |
| 2 | B needs 3 pages, 2 free. C arrived later (same step, larger id) and holds 1, so evict C (12 tokens) and readmit B, regenerating 34. A finishes | 5 |
| 3 | readmit C, regenerating 12. B and C finish | 4 |

## 5. Benchmark protocol

**Kernel time** (`median_us` and quartiles on GPU rows) comes from a `cudaEvent` pair. Between the start and stop events only kernel launches are enqueued. Every allocation, host-side build and copy happens before the start event: the block tables, offsets, lengths, Q and chunk tables of all `M` batches are uploaded and the stream is synchronised first.

**Wall time** (`wall_us`) is host `steady_clock` per launch with `cudaStreamSynchronize` after every launch, over the same `M` batches (median over repetitions). It includes launch and synchronisation, which a real decode step also pays. CPU rows have `wall_us = median_us`. **Speedups between CPU and GPU use `wall_us`; effective bandwidth uses kernel time.**

**Uploads.** `mode=upload`, `impl=table_upload` rows time the per-step cost that paging adds: from the `cudaMemcpyAsync` of one batch's block table out of pinned memory to the return of `cudaStreamSynchronize`. `bytes` is the table size. CPU times use `std::chrono::steady_clock`. 

**Repetitions.** Each configuration gets a warm-up and then at least 20 repetitions; results report the median, quartiles, minimum and maximum. Headline numbers come from at least 3 independent jobs.

**Cold caches.** One 2048-token request is only 32 MiB, which fits in a large L2 or L3. Each timed sample therefore runs `M` launches over `M` *different* batches with the same shape, with `M >= 1` chosen so that the sample reads at least 8x the GPU L2, or at least 2x the total CPU L2 + L3 of the host. Batches are visited in the same cyclic order every time. Reported latency is the sample time divided by `M`. Any result that reuses cached data is labelled `cache=warm`.

CUDA cannot report the L2 size or nominal bandwidth, so `bench_gpu` has a table keyed by device name: A100-SXM4-80GB 40 MiB and 2039 GB/s, A100-SXM4-40GB 40 MiB and 1555 GB/s, L40 and L40S 96 MiB and 864 GB/s, H100 80GB HBM3 50 MiB and 3350 GB/s, H200 50 MiB and 4800 GB/s. `--l2-mib` and `--peak-gbps` override it. An unknown device uses 128 MiB, peak `none`, and a warning. CPU cache sizes come from sysfs, with `--llc-mib` to override.

**Launch floor.** An empty kernel is timed the same way (`cuda_empty`). The floor applies per kernel launch, and `kernels` records how many a variant makes (split-K and basic make more than one). Differences smaller than the floor are not meaningful.

**Interleaving.** Within one repetition every variant runs once, in a rotated order, so clock drift affects them equally. Kernel time and wall time are taken in two separate phases, so the two columns agree only to a few percent, and a row can show wall time slightly below kernel time.

**Effective bandwidth** is `bytes / time`, where bytes = `sum over slots of heads * 128 * (2 * 2 * n + 2 + 4)`: K and V at 2 bytes, one FP16 query row, one FP32 output row. Padding, block tables, chunk tables and scratch are not counted. Scratch is small: split-K partials add about 1.6% at chunk 128 (3.2% at chunk 64), and the basic kernel's scores under 5%. The main comparison is with `cuda_read`, a kernel that only reads the same amount of memory. The nominal peak is a secondary line.

**Fragmentation.** There are two pools of equal size, one per placement, both filled before timing. Pages are allocated slot by slot with one `alloc(n)` call each. The pool size is the larger of 4 GiB and twice the bytes of the `M` batches, limited by free memory, so shuffled pages span far more than the caches and TLB reach. If memory limits it, the row records the smaller `pool_pages`. Small configurations therefore scatter their pages more sparsely than large ones (about 10% versus 50% of the pool).

**What contiguous vs paged measures.** The two layouts differ in two ways: the table lookup, and the data order (a contiguous buffer keeps each head's tokens together across the whole sequence, a page keeps all heads of 16 tokens together). Contiguous vs paged-ordered measures both together; ordered vs shuffled isolates placement. Equal power-of-two lengths make every block stream addresses that are equal modulo a large power of two, so the benchmark also runs lengths that are multiples of 16 but not powers of two, and the mixed-length mode serves as a cross-check.

**CPU fairness.** Speedups quote the AVX2 baseline, not the scalar reference. The thread count is always set explicitly and never exceeds the CPUs requested from HTCondor. Threads are not pinned, because HTCondor does not give the job an exclusive set of cores; the load average is recorded instead. CPU results are grouped by the `cpu` metadata key and never combined across CPU models. The baseline for speedups runs inside the GPU job, so both sides come from the same node.

**Occupancy.** Hardware counters are not available on CHTC (`ncu` fails with `ERR_NVGPUCTRPERM`), so occupancy is theoretical, computed from each compiled kernel's registers and shared memory.

## 6. File formats

All CSVs start with `# key=value` comment lines, then a header row.
Metadata keys: `gpu, driver, cuda, gpu_l2_bytes, gpu_peak_gbps, gpu_sms, cpu, cpu_threads, cpu_cache_bytes, loadavg, host, date, seed, args`. Missing metadata is written as `none`. In rows, numeric fields that do not apply are 0 and string fields are `none`. `job` is the environment variable `CPA_JOB` (`cluster.process`), or `none`.

**Trace** (`traces/*.csv`): `id,arrival,prompt_len,output_len`. `prompt_len >= 1` and `output_len >= 1`. `arrival` and extra columns such as `turns` are optional. Without `arrival`, the replay generates seeded Poisson arrivals.

**Attention benchmarks** (`bench_gpu`, `bench_cpu`):
`mode,impl,layout,placement,cache,threads,heads,batch,ctx,chunk,kernels,blocks,launches,reps,pool_pages,bytes,median_us,p25_us,p75_us,min_us,max_us,wall_us,eff_gbps,job`
- `mode`: `latency`, `layout`, `splitk`, `mixed`, `floor`, `upload` or `threads`. `cuda_empty` appears with `mode=floor` and `cuda_read` with `mode=layout`; both have `layout=none`.
- `blocks` is the main kernel's grid size. Compared with `gpu_sms * max_blocks_per_sm` it shows how full the GPU is, which is our substitute for measured SM utilisation.
- `layout`: `contig` or `paged`. `placement`: `ordered`, `shuffled` or `none`.
- `launches` is `M`. `bytes` and all times are per launch. `eff_gbps = bytes / median`, in 1e9 bytes/s.
- `mixed` uses sequence lengths drawn from a trace; `ctx` is then the mean length.

**Occupancy** (`bench_gpu --mode occupancy`):
`kernel,layout,threads_per_block,registers,shared_bytes,max_blocks_per_sm,max_warps_per_sm,active_warps_per_sm,occupancy`

**Replay, per step** (`replay --steps-csv`):
`step,running,waiting,pages_used,pages_free,admitted,readmitted,evicted,prefill_tokens,regen_tokens,appended_tokens,sched_us,upload_us,gen_us,attn_us`

**Replay, per request** (`replay --requests-csv`, rows in trace order):
`id,arrival,prompt_len,output_len,first_admit_step,finish_step,latency_steps,evictions,regen_tokens`

`latency_steps = finish_step - arrival + 1`. `regen_tokens` is the request's share of the total.

**Replay, summary** (`replay --summary-csv`, one row appended per run):
`trace,policy,evict_on_admit,pool_pages,placement,executor,kernel,heads,max_running,rate,arrival_seed,gpu,job,requests,rejected,steps,last_step,admissions,evictions,prefill_tokens,regen_tokens,generated_tokens,peak_pages,mean_pages,peak_running,mean_latency_steps,p95_latency_steps,sched_ms,upload_ms,gen_ms,attn_ms,wall_ms,checksum,watermark,policy_seed,max_evictions_per_request`
- `steps` counts executed steps (rows of the steps CSV). `last_step` is the final step number, which is larger if the counter ever jumped.
- `admissions` counts first admissions and readmissions. Latency is `finish_step - arrival + 1`.
- The last three columns were appended later, so a file started by an older build has no such columns; do not append new rows to it. `policy_seed` is 0 unless `policy=random`. `max_evictions_per_request` is the largest eviction count of any one request.
- `pool_pages` is 0 for an unlimited pool, as on the command line; `peak_pages` shows what it used.
- `wall_ms` is host time for the whole loop, without the checksum copies (`checksum_us`) and without the time spent printing the `--log-every` lines. Regeneration time (`gen_ms`) is the cost of writing synthetic data, not of real prefill.

## 7. Programs

| Program | Purpose |
|---|---|
| `build/test_cpu` | Host-only tests: data generator, CPU attention, allocator, scheduler, traces |
| `build/test_gpu` | Every CUDA variant against the scalar reference; regeneration; simulate vs GPU replay |
| `build/bench_cpu`, `build/bench_gpu` | Attention benchmarks |
| `build/replay` | Trace replay on a GPU, or `--executor sim` |
| `build/replay_sim` | Same program built without CUDA |

**Command lines** (all programs accept `--help`; lists are comma-separated):

```
replay     --trace F --policy newest|largest|oldest|smallest|random|maxrem|minrem --pool-pages N
           [--executor gpu|sim] [--kernel basic|opt|splitk]
           [--chunk 128] [--heads 32] [--max-running 256] [--placement ordered|shuffled] [--evict-on-admit] [--watermark F]
           [--rate R] [--arrival-seed S] [--data-seed S] [--page-seed S] [--policy-seed S]
           [--fit-pages N] [--steps-csv F] [--requests-csv F] [--summary-csv F] [--log-every N] [--checksum]
bench_gpu  --mode latency|layout|splitk|mixed|floor|upload|occupancy|all --csv F [--occupancy-csv F]
           [--heads 32] [--batches 1,8,32,64] [--ctx 128,256,512,1024,2048] [--chunks 64,128,256,512]
           [--trace F] [--reps 20] [--seed S] [--l2-mib N] [--peak-gbps X] [--quick]
bench_cpu  --mode latency|threads|all --csv F [--threads N] [--heads 32] [--batches 1,8,32]
           [--ctx 128,256,512,1024,2048] [--reps 20] [--seed S] [--llc-mib N] [--quick]
```

- `--pool-pages 0` means a pool large enough for every request at once. `--fit-pages` defaults to the pool size.
- `--rate` gives mean arrivals per step and is required if the trace has no `arrival` column.
- `--log-every N` prints a readable line every N steps and for every eviction, for the demo.
- `--quick` uses few sizes and repetitions, to check that the program works.

`make cpu` builds everything that needs no CUDA, `make` builds everything, and `make test` runs both test programs and exits non-zero on any failure.
