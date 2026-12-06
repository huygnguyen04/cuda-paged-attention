# Stretch results

This file extends [RESULTS.md](RESULTS.md) (the baseline, tag `v1.1`) with the work done afterwards on the `stretch` branch. It is written for the report and the slides. Scheduler rules are specified in [DESIGN.md](DESIGN.md) sections 4, 6 and 7.

- **Goal 3 is GPU measurement** on an NVIDIA H200 on CHTC (132 SMs, same container and method as the baseline).
- **Goals 1, 2, 4, 5 and 7 are simulation or arithmetic.** They use the same scheduler as the baseline in simulate-only mode (`replay_sim`, no GPU), or closed-form sums over the trace files. Every count is deterministic. A decode step costs one unit and a regenerated token costs nothing unless a section says otherwise.
- Goals 6, 8 and 9 of the plan were not done (section 9).

Numbers are quoted as they appear in `results/stretch/*.csv`. Means over seeds are shown as integers or to 3-4 significant figures. Percent changes are computed here from the quoted means and rounded to 0.1%. "(inferred)" marks a conclusion that was not measured directly. "Derived here" marks a number computed for this document from the named CSV; it is not a CSV column.

**The plan** is the planning document written before the experiments (`STRETCH_GOALS.md`, kept by the author outside the repository). It lists goals 1-9 with a prediction for each, and the "Prediction check" bullets compare the results with it. **The prototype** is an uncommitted early simulator run (3-5 seeds) whose numbers the plan quotes as predictions.

**Reproduce.** Run from the repository root. `python` is the project environment (`scripts/requirements.txt`). Analysis scripts write to `results/stretch/` and `plots/stretch/`.

| Goal | Data | Analysis |
|---|---|---|
| 3 | On the CHTC access point: `bash chtc/submit.sh stretch_splitk -a NRUNS=3` (default and 64-register builds, out-of-sample grid; the submit file's default is 1 run, and the data here are 1 + 2 runs) and `bash chtc/submit.sh stretch_regcap` (default, 56- and 48-register builds; 2 runs). Outputs return to `~/cpa-jobs/<run>/out_<n>/`; copy `stretch_*.csv` and `registers_*.txt` from there into `results/stretch/`. | `python scripts/stretch_splitk.py` |
| 1, 2 | `bash chtc/submit.sh stretch_sweep` (CPU job, about 3 minutes), or locally `CPA_OUT=<dir> CPA_JOB=local CPA_REPLAY=build/local/replay_sim.exe bash chtc/jobs/stretch_sweep.sh`. The sweep summary and the per-request tarball are not in the repository (section 10), so the analysis needs a rerun of the sweep or the author's copies. | `python scripts/stretch_policies.py --summary <sweep_summary csv> --requests <sweep_requests tar.gz>` |
| 4 | none (reads the committed `results/replay_summary_*.csv` and `results/steps/`) | `python scripts/stretch_price_regen.py` |
| 5 | needs the local LMSYS parquet (never in the repository; default path `../data/lmsys-chat-1m/lmsys-data.parquet`, or `--parquet <file>`) and a CPU build of the simulator (`make BUILD=build/local cpu`; the script's default is `--exe build/local/replay_sim.exe`, so pass `--exe build/local/replay_sim` on Linux) | `python scripts/stretch_lmsys_samples.py --scratch <folder outside the repo>` |
| 7 | none (reads `traces/*.csv`) | `python scripts/stretch_page_waste.py` |

**Jobs.** Goal 3: clusters 9268863 (1 run), 9268876 (2 runs) and 9287002 (2 runs). GPU `make test` of the stretch code (`bash chtc/submit.sh test`; that submit file does not pin a GPU model): cluster 9286877, 77 of 77 CPU groups and 58 of 58 GPU groups passed on an H200. Goals 1-2: CHTC job 9287364 is the job of record (186 s, 4550 replays, `test_cpu` 77 of 77 groups, regression check passed: the 12 committed `lmsys_500` rows were reproduced exactly). The sweep was first run locally (309 s). The job's summary is identical to the local one cell for cell (4550 rows, every column except `gpu`, `job` and the `*_ms` timings), so the analysis outputs are the same for both.

## 1. Summary

| Goal | Question | Answer | Evidence | Confidence |
|---|---|---|---|---|
| 3a | Is split-K's 9% paged advantage an occupancy effect? | Largely, on the one clean test. With both layouts at 9 blocks per SM (56-register cap, 2 jobs) the median paged/contiguous ratio is 0.989, against 0.905 in the default build (7 against 8 blocks per SM). The 0.65-0.68 dip at 1024 blocks becomes 0.97 with the 64- and 56-register caps and 0.92 with the 48-register cap (which spills). A paged advantage of 0-5% (median 1%) remains; it is not an occupancy effect and is unexplained. | `splitk_ratio_summary.csv`, `splitk_ratio.csv`, `splitk_occupancy.csv`, `fig_s3_regcap.png` | Medium. One clean build (cap56, 2 jobs). Occupancy was changed only through the register cap, so it is confounded with code generation. The 48-register build (equal occupancy, spills, control moved) gives 0.926. |
| 3b | Can a rule that sees only lengths, heads and block capacity pick the kernel and chunk? | Partly. Out of sample it is within 1.14x (contiguous) and 1.21x (paged) of the best measured variant, median 1.00x and 1.01x. The optimized kernel alone is 2.85x in the median. A fixed chunk of 256 has a similar median (1.03-1.04x) but a worst case of 2.3-2.4x; a fixed chunk of 64 has a similar worst case (1.24-1.32x) but a median of 1.10-1.11x. The rule's first step (use the optimized kernel for large uniform batches) was wrong in all 8 cells where it fired. | `splitk_rule.csv`, `fig_s3_rule.png` | Medium. 20 cells per layout, 4 of them mixed-length; the rule is not wired into the replay. |
| 1 | Which victim rule wastes least? | Evict-smallest regenerates the fewest tokens in every configuration that evicts (0.24-0.72x of evict-newest on LMSYS), with 1.3-2.7x as many evictions and about twice the worst-case evictions of a single request (17-28 against 8-11). Evict-largest never beats evict-newest on regenerated tokens (0 of the 352 seed pairs that are not ties; 380 pairs in all). | `policies_summary.csv`, `fig_s1_policies_drain.png`, `fig_s1_policies_rho.png` | High for the ranking in this simulator. Regeneration is unpriced. |
| 2 | What does an admission watermark buy? | A reserve of 3-11 pages (1% of pools of 256-1024 pages) cuts regenerated tokens by 15-48% in all 27 cells (10 of 10 seeds each). The saving follows the reserve in pages, not the fraction: under evict-newest, 6 pages save 29-32% at every pool size (26-35% across the three swept rules). Steps change by -1.2% to +0.9%; p95 latency changes by -9.7% to +7.9%. | `watermark_summary.csv`, `fig_s2_watermark.png` | High for the direction. Whether it pays depends on an unmeasured prefill speed, and for evict-smallest the break-even is low (206-896 in 6 of 9 cells). |
| 4 | Do the baseline conclusions survive a price on regeneration? | Yes on LMSYS: evict-newest has no more steps and fewer regenerated tokens than evict-largest at every pool that evicts (at pool 4096 the two schedules are identical), so no price flips it. Eviction at admission is never the best option at any price, because evict-newest beats it on both terms. Three flips exist among the committed pairs, at 1,065, 1,793 and 8,127 tokens per decode step. | `price_breakeven.csv`, `fig_s4_priced.png` | High for the accounting. It is not a re-simulation, and no prefill speed was measured. |
| 5 | Is "evict-largest regenerates 1.7-2.2x" a property of one 500-request sample? | The direction is not; the range is. Over 19 new disjoint samples the ratio is 2.11-2.17 on average (sd 0.26-0.30, range 1.41-2.71), and evict-largest regenerates more in every sample. The baseline range understated the spread. Part of the spread is schedule noise: on one sample, 10 arrival seeds give an sd of 0.10-0.25. | `lmsys_groups.csv`, `lmsys_paired.csv`, `fig_s5_lmsys_spread.png` | Medium. One shard of six; each sample has one arrival draw, so length and schedule variation are not separated. |
| 7 | How much memory do 16-token pages waste? | 1.33% of allocated slots on `lmsys_500` (1.37% on `lmsys_5000`), against 5.35% at 64 tokens and 10.28% at 128. | `page_waste.csv`, `fig_s7_page_waste.png` | High (exact arithmetic). The eviction side was not run. |

All files named in this document are under `results/stretch/` and `plots/stretch/` unless a path is given.

## 2. Goal 3: split-K occupancy test and a selection rule

### Question

RESULTS.md reports that split-K runs 9% faster on paged memory than on contiguous memory (median ratio 0.906, as low as 0.66) and names occupancy as the likely cause, unconfirmed. (a) Does the advantage disappear when both layouts fit the same number of blocks per SM? (b) Can a rule that sees only the batch lengths, the head count and the resident block capacity choose between the optimized kernel and a split-K chunk size?

### Method

**(a) Register caps.** The same source was built four ways in separate build directories: default, and with `-maxrregcount=64`, `56` and `48` added to `GENCODE` (builds `cap64`, `cap56`, `cap48`). No source file changed. Each build had to pass the full `make test` before it was measured; all did (58 of 58 GPU groups each).

- Jobs: default 5 runs (9268863.0, 9268876.0-1, 9287002.0-1), cap64 3 runs (9268863.0, 9268876.0-1), cap56 and cap48 2 runs each (9287002.0-1). The 4 baseline jobs are included as build `committed`; their register counts match the default build.
- Each build ran `bench_gpu --mode all --batches 1,8,32,64 --ctx 128,256,512,1024,1040,2048,2064,4096,8192 --reps 20` with 32 heads.
- The ratio is paged kernel time / contiguous kernel time from the `layout` mode rows, which time both layouts on the same uniform batch in the same job. Split-K uses the default chunk of 128 tokens. The ratio is taken per job, then the median over jobs per cell (36 cells), then summarised over cells. "ctx >= 256" is the 32 cells without context 128.
- Registers and blocks per SM come from the CUDA occupancy API in the same job. Capacity = blocks per SM x 132 SMs. A "wave" is one capacity's worth of blocks; a grid larger than the capacity needs more than one wave.
- Spills come from `ptxas -v` (`registers_<build>.txt`, a `uniq -c` listing). The spill column below counts distinct non-zero spill lines, with the number of kernel instantiations they cover in brackets. The files do not name kernels.
- Occupancy was changed only through the register cap. No build changes blocks per SM without also changing register allocation, so this design cannot separate the two.

**(b) Selection rule.** Inputs: the lengths L of the batch, heads H = 32, and capacity C of the split-K chunk kernel for the layout (default build: 924 blocks contiguous, 1056 paged).

1. If `len(L) * H >= C` and `max(L) / mean(L) < 1.2`: use the optimized kernel.
2. Otherwise chunk = `sum(L) * H / C`, rounded up to a multiple of 64, clamped to 64-512, snapped up to a measured chunk.
3. If that chunk covers the longest sequence, use the optimized kernel; otherwise split-K at that chunk.

The rule is scored offline as (time of its pick) / (time of the best measured variant) per cell. Candidates are the optimized kernel and split-K at every measured chunk. Times are the median over jobs.

- In sample: the 4 baseline jobs, 36 uniform and 4 mixed-length cells per layout, chunks 64-512. The rule was designed on these data.
- Out of sample: default build, jobs 9268863.0 and 9268876.0-1. Uniform cells: batches 2, 4, 16, 48 x contexts 384, 768, 3072, 6144 (16 cells). Mixed cells: batches 2, 4, 16, 48 with lengths drawn from `traces/lmsys_500.csv` (4 cells, max/mean 1.40 to 4.69). Chunks 64-2048. None of these batch sizes, contexts or the chunks 1024 and 2048 were measured before.

### Results

Figure: `fig_s3_regcap.png`. Table from `splitk_ratio_summary.csv` (ordered pages) and `splitk_occupancy.csv`. "regs / blk" is registers per thread / blocks per SM of the split-K chunk kernel.

| Build | Jobs | Contiguous regs / blk | Paged regs / blk | Split-K ratio, ctx >= 256: median (min-max) | Split-K ratio, the three 1024-block cells | Optimized kernel ratio, ctx >= 256 median | Distinct non-zero spill lines (kernel instantiations) |
|---|---|---|---|---|---|---|---|
| committed | 4 | 68 / 7 | 63 / 8 | 0.906 (0.662-1.002) | 0.647-0.682 | 0.996 | not recorded |
| default | 5 | 68 / 7 | 63 / 8 | 0.905 (0.662-1.004) | 0.648-0.680 | 0.996 | 0 |
| cap64 | 3 | 62 / 8 | 56 / 9 | 0.950 (0.894-1.010) | 0.971-0.975 | 1.000 | 0 |
| cap56 | 2 | 56 / 9 | 54 / 9 | 0.989 (0.946-1.005) | 0.972-0.973 | 0.995 | 2 (4) |
| cap48 | 2 | 48 / 10 | 48 / 10 | 0.926 (0.882-0.998) | 0.921-0.924 | 0.975 | 6 (15) |

- With shuffled pages the split-K medians are 0.916 (default), 0.955 (cap64), 0.999 (cap56) and 0.934 (cap48).
- The `latency` and `splitk` benchmark modes at chunk 128 give the same medians to within 0.003 for default, cap64 and cap56, and within 0.012 for cap48 (printed by the script).
- At context 128 the optimized kernel's paged/contiguous ratio is 0.91-0.96 in every build (default 0.934-0.959, cap64 0.941-0.962, cap56 0.923-0.937, cap48 0.910-0.937).
- Split-K ratio by grid size (derived here from `splitk_ratio.csv`, ordered pages, ctx >= 256). The 7 cells of at most 544 blocks fit in one wave on both layouts in every build; their ratio is 0.949-1.004 (default), 0.954-1.010 (cap64), 0.946-1.001 (cap56) and 0.951-0.998 (cap48). The 23 cells above 1056 blocks have medians of 0.901 (default), 0.935 (cap64), 0.990 (cap56) and 0.919 (cap48).
- The minimum of cap64, 0.894, is the 2304-block cell (8 x 1040): 2 waves at the paged capacity of 1188 blocks, 3 at the contiguous capacity of 1056.
- The control at large batches (optimized kernel, batches 32 and 64, ctx >= 256; derived here from `splitk_ratio.csv`): 0.985-0.997 (default), 0.989-1.000 (cap64), 0.965-0.999 (cap56), 0.944-0.959 (cap48). In cap48 the optimized kernel's contiguous time is 7-10% above the default build in those cells and its paged time 3-5% above.

Kernel time of each capped build relative to the default build, median over the 32 ctx >= 256 cells, ordered pages. Derived here from the `contig_us` and `paged_us` columns of `splitk_ratio.csv`; it is not a column of any CSV.

| Build | Split-K contiguous | Split-K paged | Optimized contiguous | Optimized paged |
|---|---|---|---|---|
| cap64 | 0.917 | 0.947 | 0.997 | 1.002 |
| cap56 | 0.868 | 0.946 | 1.011 | 1.012 |
| cap48 | 0.915 | 0.948 | 1.050 | 1.026 |

These medians hide a dependence on grid size. cap56 against the default build, cell by cell (derived here):

- Split-K contiguous: 0.973-1.041 in the 7 cells of at most 544 blocks; 0.675-0.896 in the 25 cells from 1024 blocks up.
- Split-K paged: 0.979-1.019 at up to 544 blocks; 0.880-1.011 from 1024 to 4352 blocks; 0.921-0.946 from 8192 blocks up. In the 23 cells above 1056 blocks its median is 0.943, against 0.944 for cap64; both builds give the paged kernel 9 blocks per SM, at 54 and 56 registers.
- The comparison is across jobs and hosts. One host ran all cap64 jobs and 3 of the 5 default jobs; cap56 and cap48 ran on two other hosts (the other 2 default jobs ran there too). A same-job comparison (jobs 9287002.0-1 built default, cap56 and cap48 together) was not tabulated. The paged/contiguous ratios are not affected, because each ratio is taken inside one job.

Rule scores, time / best measured variant, from the summary rows of `splitk_rule.csv`. Figure: `fig_s3_rule.png`.

| Set | Layout | Cells | Rule: median / worst | Optimized kernel only | Fixed chunk 64 | Fixed chunk 128 | Fixed chunk 256 |
|---|---|---|---|---|---|---|---|
| In sample (committed) | contiguous | 40 | 1.000 / 1.296 | 1.388 / 12.805 | 1.167 / 1.502 | 1.192 / 1.732 | 1.150 / 2.532 |
| In sample (committed) | paged | 40 | 1.000 / 1.042 | 1.587 / 18.506 | 1.164 / 1.498 | 1.103 / 1.503 | 1.062 / 2.510 |
| Out of sample | contiguous | 20 | 1.000 / 1.139 | 2.855 / 8.924 | 1.099 / 1.317 | 1.096 / 1.454 | 1.040 / 2.363 |
| Out of sample | paged | 20 | 1.007 / 1.215 | 2.850 / 8.966 | 1.106 / 1.241 | 1.071 / 1.416 | 1.034 / 2.290 |
| Out of sample, mixed only | contiguous | 4 | 1.001 / 1.125 | 3.790 / 4.593 | 1.001 / 1.123 | 1.205 / 1.433 | 1.576 / 2.355 |
| Out of sample, mixed only | paged | 4 | 1.000 / 1.021 | 4.189 / 4.636 | 1.079 / 1.198 | 1.198 / 1.402 | 1.534 / 2.290 |

The figure shows only the optimized kernel, fixed chunk 128 and the rule. Out of sample the rule picked the optimized kernel in 8 cells (batch 48 at contexts 384, 768, 3072 and 6144, both layouts). The optimized kernel was the best measured variant in none of the 40 out-of-sample cells, and in 36 of the 80 in-sample cells.

Out-of-sample misses above 1.05 (rule score, rule pick, best variant):

| Layout | Cell (batch x context) | Score | Rule pick | Best |
|---|---|---|---|---|
| paged | 48 x 6144 | 1.215 | optimized | chunk 1024 |
| paged | 48 x 3072 | 1.193 | optimized | chunk 512 |
| paged | 4 x 6144 | 1.146 | chunk 512 | chunk 256 |
| paged | 16 x 768 | 1.103 | chunk 512 | chunk 128 |
| paged | 48 x 768 | 1.092 | optimized | chunk 128 |
| paged | 48 x 384 | 1.055 | optimized | chunk 256 |
| contiguous | 48 x 6144 | 1.139 | optimized | chunk 2048 |
| contiguous | 48 x 3072 | 1.133 | optimized | chunk 2048 |
| contiguous | mixed, batch 16 (mean 505) | 1.125 | chunk 512 | chunk 128 |
| contiguous | 48 x 768 | 1.083 | optimized | chunk 512 |
| contiguous | 16 x 3072 | 1.072 | chunk 512 | chunk 256 |

### Interpretation

- **The data support occupancy as the cause of most of the gap, but do not isolate it.** The default contiguous chunk kernel fits 7 blocks per SM (924 blocks) and the paged one 8 (1056). The three 1024-block cells fit in one wave on paged memory only, and there the ratio is 0.65-0.68. In every capped build the contiguous kernel holds at least 8 blocks per SM and those cells move to 0.92-0.98. With equal occupancy (cap56, 9 and 9 blocks per SM; 2 jobs on two H200 hosts; one 4-byte spill in a contiguous chunk-kernel instantiation according to the author's progress log, which is outside the repository) the median is 0.989.
- **What supports it beyond the medians.** Cells that fit in one wave on both layouts (at most 544 blocks) are 0.95-1.01 in every build, so the whole shift is in cells above one wave (median 0.901 default, 0.935 cap64, 0.990 cap56). The minimum of cap64 falls on a second wave boundary (2304 blocks: 2 waves paged, 3 contiguous), which is what unequal occupancy predicts. The paged kernel's time is the same at 54 and 56 registers when both give 9 blocks per SM.
- **What limits it.** Occupancy and register allocation changed together in every build, so another code-generation effect of the cap cannot be excluded. Only cap56 is a clean equal-occupancy test, with 2 jobs. cap48 also has equal occupancy (10 and 10) and gives 0.926, but it is not a valid test (see the caveats).
- **A paged advantage of 0-5% is left (median 1%).** At cap56 the per-cell range is 0.946-1.005. The single-sequence cells of 256-544 blocks (batch 1, contexts 1024, 1040 and 2064) are 0.946 / 0.956 / 0.956 at cap56 and 0.949 / 0.958 / 0.957 in the default build, where they fit in one wave on both layouts. So this part was there before the cap and is not an occupancy effect. At context 128 the optimized kernel is 4-9% faster on paged memory in every build although its occupancy is equal in all of them (64 / 8 on both layouts by default). Neither effect is explained.
- **Prediction check.** The plan gave about 75% that the 64-register cap would move the median to about 1.0. It moved to 0.950, because the cap also shrank the paged kernel (63 to 56 registers, 8 to 9 blocks per SM), so occupancy stayed unequal. The plan expected the paged chunk kernel and the optimized kernel to be unchanged controls; they were not. The 56-register build was added for that reason. The prediction for the 1024-block cells (0.95-1.05) held for cap64 and cap56.
- **Capping registers speeds up split-K on large grids only.** With a 56-register cap the contiguous split-K kernel is 10-33% faster than the default build from 1024 blocks up, and the paged one 5-8% faster from 8192 blocks up (medians over all ctx >= 256 cells: 0.868 and 0.946). On grids of at most 544 blocks the cap56 kernels are within -3% to +4% of the default. The optimized kernel is about 1% slower. A per-kernel cap on the split-K chunk kernel would keep the gain without touching the other kernels (inferred; not built). The shipped binaries are the default build.
- **The chunk formula (steps 2-3) works; the gate (step 1) does not.** Out of sample the rule never exceeds 1.21x, while the optimized kernel alone is 2.85x in the median and up to 8.97x. But the gate fired in 8 cells (batch 48, both layouts) and was wrong in all 8: the optimized kernel took 2-21% longer than the best split-K chunk there (optimized time / best time - 1; rule scores 1.019 to 1.215). Seven of the eleven misses listed above come from the gate, including the two largest (paged 48 x 6144 and 48 x 3072) and four of the six largest; the other two of the six largest (paged 4 x 6144 and contiguous mixed batch 16) are chunk-formula picks. With step 1 removed, steps 2-3 would pick chunk 512 at contexts 768, 3072 and 6144 and score 1.000-1.017 in those 6 cells (derived here from the `chunk512` column; not re-scored by the script). The two context-384 cells would not change, because step 3 also picks the optimized kernel there. In sample the gate fired at batches 32 and 64 on contiguous memory, but only at batch 64 on paged memory (32 x 32 = 1024 blocks is below the paged capacity of 1056). In every cell where it fired, the optimized kernel was the best measured variant. That grid has no batch between 32 and 64 and no chunk above 512.
- **Against the best fixed chunk the rule's gain is modest.** Fixed chunk 64 has an out-of-sample worst case of 1.32x (contiguous) and 1.24x (paged), close to the rule's 1.14x and 1.21x, but costs 10% in the median (1.10x and 1.11x against 1.00x and 1.01x). Fixed chunk 256 matches the rule's median (1.03-1.04x) but fails on short single sequences and on mixed lengths (worst 2.29-2.36x). The rule gets both a median near 1.00x and a worst case near 1.2x.
- **Where the rule is wrong (inferred from the misses).** (1) The gate in step 1 ignores wave quantization. At batch 48 (1536 blocks, 1.45 waves paged and 1.66 contiguous) it picks the optimized kernel although split-K is faster from context 384 up. (2) The chunk formula picks chunks that are too large at small and moderate work (paged 4 x 6144, 16 x 768). The 512 clamp is not a material problem overall, but it is not free. Where it binds, it cost up to 3.2%. In paged 4 x 6144 it worsened the miss from 1.1106 (unclamped chunk 1024) to 1.1459 (chunk 512). It cost 2.2% in contiguous 4 x 6144 (1.0215 against 1.0000) and 1.0% in contiguous 16 x 3072 (1.0718 against 1.0609). It helped more in five other cells: contiguous 16 x 6144 (1.0805 to 1.0000), paged 16 x 3072 (1.1964 to 1.0000), paged 16 x 6144 (1.2126 to 1.0131), and the batch-48 mixed cells (contiguous 1.2104 to 1.0019, paged 1.3344 to 1.0213).
- **Prediction check for the rule.** The plan expected about 1.2x on paged memory for uniform lengths (measured worst 1.215) and a contiguous worst case near 1.3x (measured 1.139). It guessed that chunk 1024 might beat 512 for large mixed batches; out of sample the best chunk for mixed batch 48 was 256 on both layouts.

### Caveats

- cap56 and cap48 have 2 jobs each. Minimum and maximum over jobs are in `splitk_ratio.csv`.
- The cap applies to every kernel, so capped builds differ from the default in more than the split-K chunk kernel. Under cap64, `basic_scores` and `basic_values` went from 32 registers / 16 blocks per SM to 56-64 / 8-9, `splitk_combine` from 32 / 16 to 40 / 12, and `opt_chunk` from 64 / 8 to 60-62 / 8. `basic_softmax` did not change. `splitk_combine` is the same on both layouts, so it probably does not bias the paged/contiguous ratio (inferred), but it changes absolute split-K time.
- cap48 is not a clean test. It equalises occupancy (10 and 10) but its ratio is 0.926, not 1.0, and its control moved: the optimized kernel, with 48 registers and 10 blocks per SM on both layouts, is 4-6% faster on paged memory at batches 32 and 64 (0.944-0.959 against 0.985-0.997 in the default build). Something other than occupancy separates the layouts in that build. Spilling that hurts the contiguous kernels more is a likely cause (not verified): the progress log attributes 16-20 bytes of spills to the chunk kernel on both layouts, and `registers_cap48.txt` shows 15 spilling instantiations (8 to 36 bytes) but does not name kernels. The 0.926 is reported and not used as evidence either way.
- cap56 is not spill-free: `registers_cap56.txt` shows 4 spilling instantiations (4 and 8 bytes). The progress log places a 4-byte spill in one contiguous chunk-kernel instantiation and the rest in the basic kernels. Its control moved slightly at batches 32 and 64 (optimized-kernel ratio down to 0.965 at 32 x 256, against 0.992 in the default build).
- Occupancy is theoretical (occupancy API). Hardware counters are still blocked on CHTC.
- The rule's form and its 1.2 threshold were chosen after seeing the in-sample data. The threshold was never exercised: no measured mixed cell has `batch * H >= C` with max/mean below 1.2. Step 1 has no out-of-sample success (0 of 8 cells).
- The out-of-sample grid is smaller than planned. Batch 24, context 1536, the extra length draws (seeds 2-4) and the synthetic traces as length sources were not run.
- The rule is an offline recommendation. It is not wired into `AttnPlan` or the replay. Capacity C differs between builds; a revised rule would be fitted on these data and would need a new held-out grid.

## 3. Goal 1: victim rules

### Question

Across arrival seeds and load levels, which victim rule gives the best trade between regenerated tokens, completion time and harm to individual requests?

### Method

- **Rules** (`--policy`): `newest`, `largest`, `oldest`, `smallest` (fewest pages, newest on ties), `random` (seeded hash), and two oracle rules `maxrem` and `minrem` (most and least remaining output; they read the true output length, which a server does not know). DESIGN.md calls them oracle bounds; they are two heuristics that use oracle information, not a bound on the best offline schedule.
- **Load.** D = mean over requests of the sum for j = 1..output_len of ceil((prompt_len + j) / 16), in page-steps per request. It depends only on the trace file: 7683.69 (`lmsys_500`), 7842.48 (`lmsys_5000`), 2610.41 (`synthetic_uniform`), 5102.09 (`synthetic_mixed`). rho = rate x D / pool, with rate in arrivals per step.
- **Regime B, overload drain.** `lmsys_500` (500 requests) at rate 0.25, pools 128-4096 pages (rho 15.01 to 0.47); `synthetic_uniform` (200 requests) at rate 0.5, pools 256-2048; `synthetic_mixed` (200 requests) at rate 0.4, pools 400-2000. Arrivals are redrawn with `--rate` for each seed, so the synthetic traces' own arrival column is not used. 14 configurations, 12 of which evict.
- **Regime A, nominal load below capacity.** `lmsys_5000` (5000 requests, extractor seed 760, not a superset of `lmsys_500`) at rho 0.5, 0.7, 0.85, 0.95 and pools 256, 512, 1024, 2048: 16 configurations.
- **Regime C, transient overload.** `lmsys_5000` at rho 1.1 and 1.5, same pools: 8 configurations.
- 10 arrival seeds (1-10) per configuration; `random` uses the arrival seed as its policy seed. `--fit-pages` is 128 for LMSYS, 256 and 400 for the synthetic traces.
- **Metrics.** Wasted fraction = regenerated tokens / (prefill tokens + generated tokens). Latency = finish step - arrival + 1, in steps. Regimes A and C use the p95 over the middle 80% of arrivals. `half_ratio` = mean latency of the second half of those requests / the first half; a point is called stationary if it is at most 1.2. Wins are per seed against evict-newest on the same seed (strictly lower).

### Results

Figures: `fig_s1_policies_drain.png` (regime B), `fig_s1_policies_rho.png` (regimes A and C). All numbers from `policies_summary.csv`, means over 10 seeds. "+/-" is the sd over the 10 seeds (the `*_sd` columns, rounded).

Regime B, `lmsys_500` at rate 0.25:

| Pool (rho) | Rule | Evictions | Regenerated tokens | Steps | p95 latency (steps) | Max evictions of one request (any seed) |
|---|---|---|---|---|---|---|
| 256 (7.50) | newest | 319.9 +/- 3.8 | 111,829 +/- 1,714 | 17,136.8 +/- 7.7 | 14,349.7 +/- 97.3 | 6 |
| 256 | largest | 130.8 +/- 5.9 | 201,488 +/- 8,385 | 19,295.2 +/- 60.4 | 16,383.3 +/- 116.6 | 15 |
| 256 | smallest | 619.7 +/- 22.8 | 66,288.5 +/- 1,812 | 16,503.3 +/- 60.7 | 13,723.6 +/- 126.5 | 15 |
| 512 (3.75) | newest | 336.9 +/- 19.4 | 100,487 +/- 6,143 | 8,104.8 +/- 17.8 | 5,694.6 +/- 107.9 | 8 |
| 512 | largest | 120.6 +/- 10.5 | 209,191 +/- 17,219 | 8,570.3 +/- 54.6 | 6,145.2 +/- 120.8 | 18 |
| 512 | smallest | 618.7 +/- 38.6 | 51,667.4 +/- 4,368 | 7,964.0 +/- 32.0 | 5,545.7 +/- 112.3 | 16 |
| 1024 (1.88) | newest | 267.6 +/- 21.0 | 91,896.5 +/- 5,682 | 4,179.3 +/- 14.9 | 1,858.3 +/- 97.2 | 6 |
| 1024 | largest | 98.5 +/- 3.3 | 185,085 +/- 6,089 | 4,281.7 +/- 24.4 | 1,955.4 +/- 88.3 | 23 |
| 1024 | smallest | 683.1 +/- 34.3 | 44,608.2 +/- 1,527 | 4,110.6 +/- 26.6 | 1,823.5 +/- 100.2 | 17 |

The sd is over arrival seeds, which all rules share, so it describes each rule's own spread; the per-seed win counts below are the paired comparison.

Spread over seeds as sd / mean, evict-newest, regime B (derived here from the `*_sd` columns): on `lmsys_500` at pools 128-1024, steps 0.01-0.36% and evictions 0-7.8%. Where evictions are rare the spread is much larger: `lmsys_500` pool 2048 has 3.6% (steps) and 65% (evictions), and `synthetic_mixed` pool 2000 has 1.7% and 28%.

All seven rules at `lmsys_500`, pool 512:

| Rule | Evictions | Regenerated tokens | Wasted fraction | Steps |
|---|---|---|---|---|
| smallest | 618.7 | 51,667.4 | 0.213 | 7,964.0 |
| newest | 336.9 | 100,487 | 0.415 | 8,104.8 |
| minrem (oracle) | 199.3 | 102,042 | 0.422 | 8,246.3 |
| random | 204.2 | 111,440 | 0.460 | 8,182.9 |
| maxrem (oracle) | 208.9 | 114,413 | 0.473 | 8,134.8 |
| oldest | 163.7 | 118,761 | 0.491 | 8,219.7 |
| largest | 120.6 | 209,191 | 0.864 | 8,570.3 |

Regimes A and C, `lmsys_5000`, pool 512: wasted fraction / p95 latency of the middle 80% (steps).

| rho | newest | largest | smallest | Stationary |
|---|---|---|---|---|
| 0.50 | 0.030 / 652.0 | 0.072 / 657.0 | 0.013 / 651.3 | yes |
| 0.70 | 0.127 / 707.2 | 0.338 / 753.6 | 0.062 / 709.0 | yes |
| 0.85 | 0.274 / 963.8 | 0.750 / 1,415.6 | 0.142 / 908.2 | yes |
| 0.95 | 0.387 / 2,157.4 | 0.877 / 5,604.1 | 0.213 / 1,654.4 | no (all three) |
| 1.10 | 0.409 / 9,982.3 | 0.905 / 14,400.6 | 0.235 / 8,617.5 | no |
| 1.50 | 0.420 / 25,637.5 | 0.920 / 30,146.6 | 0.240 / 24,179.3 | no |

Wasted fraction under evict-newest at rho 0.5: 0.104 at pool 256, 0.030 at 512, 0.002 at 1024, 0.0001 at 2048.

Seed pairs won against evict-newest (ties in brackets). Regime B has 140 pairs, of which 20 are from the two configurations that never evict; regime A has 160; regime C has 80.

| Rule | Metric | B | A | C |
|---|---|---|---|---|
| smallest | regenerated tokens | 113 (20) | 152 (8) | 80 (0) |
| smallest | steps | 86 (40) | 64 (92) | 80 (0) |
| smallest | p95 latency | 96 | 94 | 80 |
| largest | regenerated tokens | 0 (20) | 0 (8) | 0 (0) |
| largest | steps | 19 (41) | 1 (80) | 0 (0) |
| largest | p95 latency | 7 | 0 | 0 |

- Evict-smallest has the lowest mean regenerated tokens in all 12 + 16 + 8 evicting configurations. Evict-largest's 0 regenerated-token wins are 0 of the 352 pairs that are not ties (380 - 20 - 8).
- Largest's 19 step wins in regime B: 10 of 10 at `synthetic_mixed` pool 1200 (1,095.5 against 1,113.6 steps, with 4.18x the regenerated tokens), 7 of 10 at `synthetic_uniform` pool 512 (1,117.7 against 1,122.6), 1 at `synthetic_uniform` pool 1024 and 1 at `synthetic_mixed` pool 2000.
- On `synthetic_uniform`, where requests are similar in size, the rules are close: smallest regenerates 0.85-0.96x of newest and largest 1.22-1.39x.

Starvation: the largest number of evictions any single request suffered, over all seeds and configurations of a regime (`max_evictions_per_request_max`).

| Rule | B | A | C |
|---|---|---|---|
| oldest | 6 | 8 | 8 |
| minrem (oracle) | 6 | 9 | 9 |
| newest | 8 | 10 | 11 |
| random | 7 | 10 | 13 |
| smallest | 17 | 23 | 28 |
| largest | 24 | 35 | 55 |
| maxrem (oracle) | 39 | 153 | 171 |

Under evict-smallest, requests in the smallest quarter by total pages take a mean share of 0.57 of all evictions in regime B (0.18 to 0.99 by configuration), 0.26 in regime A and 0.30 in regime C. Their p95 latency against evict-newest: on `lmsys_500` it is 2.2-5.2% lower at pools 128-1024 (pool 512: 5,276.1 against 5,396.7 steps) and 4.2% higher at pool 2048 (110.4 against 106.0); on `synthetic_mixed` it is 4.4% higher at pool 1200 (414.4 against 397.1) and 9.6% higher at pool 2000 (152.8 against 139.4); on `lmsys_5000` it is 5.5% higher at rho 0.85, pool 2048, and 1.0% higher at rho 0.7, pool 1024. Over all 36 evicting configurations it is higher in 9 (the other four by less than 1%), equal in 2 and lower in 25, by up to 40% at rho 0.95, pool 256 (derived here from `small_p95_latency_mean`).

### Interpretation

- **Eviction count and wasted work rank the rules in opposite orders.** Smallest evicts most often and wastes least; largest evicts least often and wastes most. This is the baseline's finding, now with five more rules, 10 seeds and three load regimes.
- **Evict-smallest is the best deployable rule in this simulator** on regenerated tokens everywhere, and on steps and p95 latency wherever the pool is under real pressure (80 of 80 pairs in regime C, 10 of 10 at `lmsys_500` pools 128-1024). Below capacity it mostly ties on steps, because idle steps are skipped and regeneration is free.
- **Knowing the remaining output did not help in the two forms tried.** Neither oracle rule (evict most or least remaining output) beats evict-smallest on regenerated tokens in any configuration, and `maxrem` produces the worst starvation of any rule. These are two heuristics, not a bound on the best offline schedule, so this does not show that no oracle-informed rule would win.
- **The starvation cost is real but smaller than evict-largest's.** One request is evicted up to 17-28 times under smallest, against 8-11 under newest and 24-55 under largest. Small requests' own p95 latency is not worse on LMSYS under pressure, and is 1-10% worse at light pressure (`lmsys_500` pool 2048; `lmsys_5000` rho 0.85 pool 2048 and rho 0.7 pool 1024; `synthetic_mixed` pools 1200 and 2000).
- **Prediction check.** The plan's prototype numbers for `lmsys_500` pool 256 (about 630 evictions, 67k tokens, 16.5k steps for smallest) match (619.7, 66,288.5, 16,503.3). The plan's judgement that evictions nearly vanish below rho of about 0.8 was wrong for small pools: at rho 0.5 evict-newest still wastes 0.104 at pool 256 and 0.030 at pool 512. Wasted work depends on the pool size relative to request size, not on rho alone; at a fixed rho a larger pool wastes less (0.002 at pool 1024).
- **Prediction check, seed spread.** The plan expected steps to vary by under 1% over seeds and eviction counts by up to about 8%. That holds where evictions are plentiful (`lmsys_500` pools 128-1024: 0.01-0.36% and 0-7.8%) and fails where they are rare (`lmsys_500` pool 2048: 3.6% and 65%; `synthetic_mixed` pool 2000: 1.7% and 28%). "Largest regenerates more than newest in 10 of 10 seeds" holds wherever the two differ: largest has 0 wins and 28 ties in 380 pairs.

### Caveats

- Simulation only. Steps charge nothing for regeneration (see goal 4), so "steps" understates the benefit of rules that regenerate less and overstates rules that regenerate more.
- First-admission prefill is unpriced too and is the same for every rule on a trace.
- Regime B is a finite-trace drain. Its numbers depend on trace length. Two of its `lmsys_500` points have rho below 1 (pool 2048 at 0.94, pool 4096 at 0.47).
- Regime A is not a steady state everywhere. 20 of 112 rows have `half_ratio` above 1.2 (column `stationary`): rho 0.85 at pool 256 (5 of 7 rules), rho 0.95 at pools 256 and 512 (all 7 rules), and rho 0.95 at pool 1024 for largest. Latency there still grows along the trace; call it nominal load, not steady state. The figure draws these points hollow. All 56 regime-C rows are non-stationary (2.13 to 2.59) by design.
- Steps are a weak cost measure below capacity. Use the p95 columns there.
- The small-request columns (`small_*`) are an addition of the analysis script, defined in its docstring.
- Rules and variants not run. The plan kept three as one-line notes: LRU (it carries no information here, because every running request is touched every step; design reasoning, inferred), least-progress (the prototype found it identical to evict-newest) and requeueing victims at the front of the queue as vLLM does (the prototype found almost no change). The two prototype statements are uncommitted and were not reproduced in this sweep.
- One LMSYS shard; Poisson arrivals; a single layer; `max_running` 256.

## 4. Goal 2: admission watermark

### Question

How much regenerated work does a small reserve of free pages at admission remove, what does it cost, and where does vLLM's default of 1% sit?

### Method

- `--watermark F`: a waiting request is admitted only if `free_pages - pages_needed >= W`, with `W = ceil(F * pool)` pages. Growth of running requests ignores W. This is the check of vLLM v0.6's block manager, except that vLLM rounds `F * pool` down. At F = 0.01, W is 3, 6 and 11 pages here at pools 256, 512 and 1024 (2, 5 and 10 in vLLM).
- Sweep: F in {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2} x rules {newest, largest, smallest} x pools {256, 512, 1024} x 10 arrival seeds, on three workloads: `lmsys_500` at rate 0.25 (drain), `lmsys_5000` at rho 0.85 and at rho 0.95. `--fit-pages 128`, so every F replays the same requests (the request filter ignores the watermark, and 128 + W fits every pool).
- Break-even price R* = regenerated tokens saved / steps added, from means over seeds, in tokens per decode step. If a regenerated token costs 1/R of a decode step, the larger F is cheaper when R < R*. "no cost" means steps did not increase. R* is given against F = 0 and against the next smaller F.
- p95 latency in this table is over all requests.

### Results

Figure: `fig_s2_watermark.png`. All numbers from `watermark_summary.csv`.

`lmsys_500`, rate 0.25, pool 512, evict-newest:

| F | W (pages) | Evictions | Regenerated tokens | Steps | p95 latency (steps) | R* against F = 0 | R* against previous F |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 336.9 | 100,487 | 8,104.8 | 5,694.6 | - | - |
| 0.005 | 3 | 262.1 | 82,331.5 | 8,114.3 | 5,704.0 | 1,911.1 | 1,911.1 |
| 0.01 | 6 | 224.6 | 70,423.2 | 8,129.8 | 5,712.6 | 1,202.5 | 768.3 |
| 0.02 | 11 | 165.1 | 50,966.1 | 8,159.6 | 5,740.1 | 903.7 | 652.9 |
| 0.03 | 16 | 131.0 | 39,130.1 | 8,202.9 | 5,773.3 | 625.4 | 273.3 |
| 0.05 | 26 | 67.4 | 21,091.1 | 8,318.5 | 5,877.0 | 371.5 | 156.0 |
| 0.1 | 52 | 17.1 | 7,413.5 | 8,656.1 | 6,247.5 | 168.8 | 40.5 |
| 0.2 | 103 | 1.3 | 282.3 | 9,682.4 | 7,268.6 | 63.5 | 6.9 |

F = 0.01 against F = 0, evict-newest (percent changes derived from the CSV means):

| Workload | Pool | W | Regenerated tokens | Steps | p95 latency | R* against F = 0 |
|---|---|---|---|---|---|---|
| `lmsys_500` rate 0.25 | 256 | 3 | -16.9% | +0.1% | +0.2% | 805.2 |
| `lmsys_500` rate 0.25 | 512 | 6 | -29.9% | +0.3% | +0.3% | 1,202.5 |
| `lmsys_500` rate 0.25 | 1024 | 11 | -46.9% | +0.3% | +0.7% | 4,023.7 |
| `lmsys_5000` rho 0.85 | 256 | 3 | -16.6% | +0.05% | +2.1% | 1,766.8 |
| `lmsys_5000` rho 0.85 | 512 | 6 | -28.9% | 0 | +0.7% | no cost |
| `lmsys_5000` rho 0.85 | 1024 | 11 | -46.8% | 0 | +0.5% | no cost |
| `lmsys_5000` rho 0.95 | 256 | 3 | -16.9% | +0.1% | +1.5% | 804.9 |
| `lmsys_5000` rho 0.95 | 512 | 6 | -30.0% | +0.2% | +4.5% | 1,963.8 |
| `lmsys_5000` rho 0.95 | 1024 | 11 | -47.8% | +0.1% | +2.9% | 8,807.0 |

Over all 27 cells (3 workloads x 3 rules x 3 pools) at F = 0.01:

- Regenerated tokens fall by 15.2% to 48.1%, in 10 of 10 seeds in every cell.
- Steps change by -1.2% to +0.9%. Under evict-largest steps do not increase in 7 of 9 cells ("no cost").
- p95 latency changes by -9.7% to +7.9%. The largest increases are evict-smallest at rho 0.95: +7.9% at pool 512 and +6.9% at pool 256. On the `lmsys_500` drain the range is -0.9% to +1.1%.
- R* at F = 0.01 for evict-smallest, at pools 256, 512 and 1024: 385.2, 254.9 and 665.2 on `lmsys_500`; 896.0, no cost and no cost at rho 0.85; 206.1, 875.3 and 2,098.1 at rho 0.95. Six of the nine are below 1,000.
- Cells with R* above 1,000 or no cost: 18 of 27 (evict-newest 7 of 9, evict-largest 8 of 9, evict-smallest 3 of 9).

Saving at equal W. Regenerated tokens removed against F = 0, evict-newest, in percent (derived here from `regen_tokens_mean`; a dash means that W was not in the sweep for that pool):

| Workload | W (pages) | Pool 256 | Pool 512 | Pool 1024 |
|---|---|---|---|---|
| `lmsys_500` rate 0.25 | 2 | 12.1 | - | - |
| `lmsys_500` rate 0.25 | 3 | 16.9 | 18.1 | - |
| `lmsys_500` rate 0.25 | 6 | 32.2 | 29.9 | 31.0 |
| `lmsys_500` rate 0.25 | 11 | - | 49.3 | 46.9 |
| `lmsys_500` rate 0.25 | 26 | 76.3 | 79.0 | - |
| `lmsys_500` rate 0.25 | 52 | 93.0 | 92.6 | 92.2 |
| `lmsys_5000` rho 0.85 | 6 | 29.4 | 28.9 | 29.4 |
| `lmsys_5000` rho 0.95 | 6 | 31.0 | 30.0 | 30.7 |

Spread of R* over seeds (derived here from the per-run sweep summary; `lmsys_500`, F = 0.01 against F = 0, paired by seed; the interval is a bootstrap over the 10 seeds of the ratio of means, rounded):

| Rule | Pool | Steps added: mean (sd; min to max) | R* | 95% interval |
|---|---|---|---|---|
| newest | 256 | 23.5 (12.2; 3 to 35) | 805 | 650-1,120 |
| newest | 512 | 25.0 (14.6; 2 to 46) | 1,203 | 860-1,900 |
| newest | 1024 | 10.7 (5.9; 3 to 21) | 4,024 | 3,030-5,780 |
| smallest | 256 | 38.1 (72.7; -116 to 140) | 385 | 180 to unbounded |
| smallest | 512 | 71.1 (37.3; 23 to 153) | 255 | 200-335 |
| smallest | 1024 | 29.7 (25.4; -9 to 71) | 665 | 440-1,320 |

### Interpretation

- **Admission control removes a large share of the waste for almost no steps.** A likely mechanism (inferred, not measured; no column separates evictions triggered by growth from those triggered at admission): each running request needs a new page every 16 steps, so a few free pages absorb growth that would otherwise force an eviction soon after an admission filled the pool. At the 1% reserve the steps have barely moved in every panel of the figure.
- **The saving is set by the reserve in pages, not by the fraction.** At a fixed F the saving grows with the pool (17%, 30%, 47% at 256, 512, 1024 pages) only because W grows with it (3, 6, 11 pages). At equal W it is the same within 3 points across pools (W = 6: 32.2%, 29.9%, 31.0%). So "1% of the pool" should not be extrapolated to larger pools. With vLLM's rounding down, the reserve at pool 256 would be 2 pages and the saving 12%, not 17%.
- **Whether it pays depends on the prefill price and on the victim rule.** For evict-newest at F = 0.01 the break-even is 805 to 8,807 tokens per decode step, or no cost at all. On the drain the 1% reserve pays for evict-newest at every pool if prefill is slower than about 800 tokens per decode step (R* 805 to 4,024), but for evict-smallest only below about 250-670. If prefill runs at 300-1,000 tokens per decode step (an unverified assumption, see goal 4), the verdict for evict-smallest, the rule goal 1 favours, falls inside or below that band in 6 of 9 cells (inferred). "Pays in most cells" is true for evict-newest and evict-largest only. Larger reserves have a low marginal break-even (for example 40.5 from F = 0.05 to 0.1 at pool 512), so they pay only if prefill is very slow.
- **R* is an order of magnitude, not a precise number.** It is a ratio of small differences: 10-70 added steps out of thousands on the drain. Over seeds the value for evict-newest at pool 512 is about 1,200 with a 95% interval of roughly 860-1,900, and for evict-smallest at pool 256 the sign of the added steps varies between seeds. The tables quote the CSV values in full; read them to two significant figures.
- **Below capacity the step count says little.** At rho 0.85 and pools 512 and 1024 the steps are identical at F = 0 and F = 0.01 for evict-newest and evict-smallest, probably because the run ends with the last arrivals whatever the reserve (inferred); "no cost" there is a property of the metric. The cost shows in p95 latency: +0.4% to +7.9% for evict-newest and evict-smallest at rho 0.85 and 0.95 (evict-largest: -9.7% to +3.7%).
- **The watermark does not replace the victim rule.** With F = 0.01 at `lmsys_500` pool 512, evict-smallest still regenerates 33,542.7 tokens against 70,423.2 for newest and 143,502 for largest.
- **Prediction check.** The prototype prediction for pool 512, evict-newest, W = 16 (about 103k to 43k tokens for about 1% more steps, break-even about 740) is close: 100,487 to 39,130.1 tokens, +1.2% steps, R* 625.4. The judgement that the watermark would change little at rho 0.85 "because there are few evictions to remove" was wrong: there are 2,002.0 evictions at pool 512 and rho 0.85 under evict-newest, and the 1% reserve removes 28.9% of the regenerated tokens at no step cost.
- **Prediction check, other points.** (1) The prototype's W = 64 point (about 5k tokens left for about 9% more steps, break-even about 130) has no exact match in the sweep. The nearest is F = 0.1 (W = 52) at pool 512: 7,413.5 tokens left, +6.8% steps, R* 168.8. Consistent. (2) "The best W scales with the number of running requests, not with pool size": the equal-W table supports the second half (the saving depends on W, not on the pool). The number of running requests was not varied on its own, so the first half is untested. (3) "The frontier has the same shape for all three rules": not for evict-largest. On `lmsys_500` its steps fall first (pool 256: 19,295 at F = 0 to 18,993 at F = 0.03) and rise only from F = 0.03 to 0.1, depending on the pool, while newest and smallest rise from the start. (4) "The small watermark's break-even lies inside the plausible band, so the conclusion is not robust": holds for evict-smallest (6 of 9 cells below 1,000) and for three other cells (evict-newest at pool 256 on the drain and at rho 0.95, both about 805; evict-largest at rho 0.85, pool 256, 634.1). In the other 18 cells R* is above 1,000 or there is no step cost.

### Caveats

- Simulation only; the price is applied afterwards, not fed back into the schedule.
- "no cost" refers to steps. p95 latency can still rise (up to +7.9%). R* carries a wide uncertainty that the CSV does not report (see the spread table).
- The rho 0.95 workload is not stationary at pools 256 and 512 (goal 1), and the `lmsys_500` workload is a drain.
- Differences from the plan and from vLLM: W is rounded up, not down; the sweep uses fractions F, not the plan's absolute page counts; the watermark may be combined with `--evict-on-admit` (the plan proposed forbidding it; the combination is tested but not swept); a pool that cannot hold its largest request plus W is refused, as in vLLM, where the plan proposed exempting an empty batch.
- Only three rules were swept with the watermark.

## 5. Goal 4: regeneration priced as prefill

### Question

RESULTS.md warns that completion time in steps charges nothing for regeneration. Once a regenerated token costs time, which baseline conclusions change, and at what prefill speed?

### Method

- Accounting on the committed baseline replays (4 jobs; counts identical across jobs). The schedule is not re-simulated.
- T(R) = steps + regenerated tokens / R, where R is the prefill speed in tokens per decode-step time.
- For configurations A and B the ranking flips at R* = (regen_A - regen_B) / (steps_B - steps_A), which exists only if one has fewer steps and the other fewer regenerated tokens. Otherwise one is cheaper at every R ("dominates").
- Pairs: evict-newest (A) against evict-largest (B) at every trace and pool (14 pairs); evict-at-admission on against off, both evict-largest, at LMSYS pools 512 and 1024; and evict-at-admission against evict-newest at the same pools.
- Sensitivity: steps are replaced by measured attention time (`attn_us`) in units of the pair's mean step. The difference is tested in milliseconds against a noise floor, the largest difference seen over the 4 jobs on a pair with identical schedules (LMSYS pool 4096: 0.538 ms; `synthetic_uniform` pool 2048: 0.065 ms; `synthetic_mixed` has no such pair).

### Results

Figure: `fig_s4_priced.png` (LMSYS pools 128-2048). All numbers from `price_breakeven.csv` (18 rows; job 9257438.0 counts).

| Pair | Trace, pool | Steps A / B | Regenerated tokens A / B | Result |
|---|---|---|---|---|
| newest / largest | `lmsys_500`, 128 | 38,061 / 43,306 | 104,611 / 178,712 | newest dominates |
| newest / largest | `lmsys_500`, 256 | 17,147 / 19,191 | 109,411 / 211,799 | newest dominates |
| newest / largest | `lmsys_500`, 512 | 8,085 / 8,545 | 105,893 / 195,220 | newest dominates |
| newest / largest | `lmsys_500`, 1024 | 4,179 / 4,283 | 84,141 / 189,142 | newest dominates |
| newest / largest | `lmsys_500`, 2048 | 2,780 / 2,780 | 10,080 / 19,750 | newest dominates (equal steps) |
| newest / largest | `synthetic_mixed`, 1200 | 1,113 / 1,091 | 14,026 / 37,460 | flip at R* = 1,065.2 |
| admission on / off | `lmsys_500`, 512 | 8,165 / 8,545 | 876,575 / 195,220 | flip at R* = 1,793.0 |
| admission on / off | `lmsys_500`, 1024 | 4,206 / 4,283 | 814,912 / 189,142 | flip at R* = 8,126.9 |
| admission on / newest | `lmsys_500`, 512 | 8,165 / 8,085 | 876,575 / 105,893 | newest dominates |
| admission on / newest | `lmsys_500`, 1024 | 4,206 / 4,179 | 814,912 / 84,141 | newest dominates |

- The other newest / largest pairs: newest dominates at `synthetic_mixed` 400, 800 and 2000 and at `synthetic_uniform` 256, 512 and 1024; the schedules are identical at `lmsys_500` 4096 and `synthetic_uniform` 2048.
- Attention-weighted: the LMSYS results at pools 128-1024 are unchanged (same sign in 4 of 4 jobs, above the floor). The admission break-evens become 4,140.9 (pool 512) and 19,684.1 (pool 1024).
- Watermark break-evens from the new sweep are in goal 2 (`r_star_*` columns of `watermark_summary.csv`).

Break-evens of the new victim rules against evict-newest. No CSV holds these and there is no priced figure for them; they are derived here from the 10-seed means in `policies_summary.csv` with the same formula.

- Evict-smallest has fewer regenerated tokens and no more steps than evict-newest in all 36 evicting configurations, so on means it is cheaper at every R.
- 14 of the other (configuration, rule) pairs flip, all in regime B. In 12 the rule takes fewer steps and regenerates more, so it wins only if prefill is faster than R*:

| Configuration | Rule: R* (tokens per decode step) |
|---|---|
| `synthetic_mixed`, pool 1200 | minrem 311; largest 1,934; oldest 4,251; random 4,892 |
| `synthetic_uniform`, pool 512 | random 301; oldest 481; minrem 559; largest 1,226 |
| `synthetic_mixed`, pool 400 | minrem 127 |
| `lmsys_500`, pool 1024 | random 2,186 |
| `synthetic_uniform`, pool 1024 | random 7,568 (the step means are 0.2 apart) |
| `synthetic_mixed`, pool 800 | random 15,947 (the step means are 0.9 apart) |

- In 2 pairs the rule regenerates less and takes more steps, so it wins only if prefill is slower than R*: `minrem` on `lmsys_500` at pool 256 (R* 61) and at pool 1024 (R* 8).
- These R* share the uncertainty described in goal 2: the step differences are mostly under 20 steps between means over 10 seeds, and no interval was computed. For `synthetic_mixed` pool 1200, largest against newest, the sweep (redrawn arrivals, 10 seeds) gives 1,934 where the committed single run on the trace's own arrivals gives 1,065.2.

### Interpretation

- **The baseline's LMSYS ranking is robust to any price.** Evict-newest beats evict-largest on both terms at every pool, so pricing regeneration only widens the gap.
- **Evict-largest wins in one committed case**, `synthetic_mixed` at pool 1200, and only if prefill is faster than 1,065 tokens per decode step.
- **Eviction at admission is never the best option at any price.** Evict-newest has fewer steps and 8-10x fewer regenerated tokens at both pools. Against plain evict-largest, eviction at admission wins only if prefill is faster than 1,793 (pool 512) or 8,127 (pool 1024) tokens per decode step (4,141 and 19,684 when steps are weighted by attention time). Whether that is reachable depends on a prefill speed that was not measured.
- **Prediction check.** The plan expected attention weighting to move break-evens by less than a factor of 2. The admission break-evens move by 2.3x and 2.4x. The conclusion (admission loses) does not change.

### Caveats

- R is a free parameter. No prefill speed was measured. The band shaded in the figure (300-1,000 tokens per step) is an unverified assumption taken from the plan, which gives "a few hundred to about a thousand tokens per step" for a 7B-class model (a reviewer's rough estimate of 300-900) without a derivation.
- Only regeneration is priced. First-admission prefill (133,163 tokens on LMSYS, the same in every configuration) cancels in R* but would add prefill / R to every curve, so the y-axis ratios in the figure overstate regeneration relative to a fully priced completion time.
- At LMSYS pools 2048 and 4096 the run is arrival-bound (the last request is admitted at step 2,112 of 2,780). Idle capacity would absorb part of the regeneration in a wall-clock system, so the priced curves there are an upper bound.
- Attention-weighted results that are not established: `synthetic_mixed` 400 keeps the unweighted verdict's sign in 4 of 4 jobs. At `synthetic_mixed` 1200 the weighting reverses the unweighted flip (R* 1,065.2) in 4 of 4 jobs (weighted steps +4.67 to +6.65 against evict-largest, so evict-newest dominates). That trace has no noise floor, so both results are "untested". `synthetic_mixed` 2000 is within noise. On `synthetic_uniform` 256 and 512 the weighting produces flips (weighted R* 32.3 and 881.8) that keep their sign in 4 of 4 jobs and exceed the floor, but at 512 one job is inside the floor and the identical-schedule pair leans the same way. They are unexplained and not established as real or as noise. Do not quote them as findings.
- Not done: swap against recompute (needs an assumed copy bandwidth), priced per-request latency, a priced figure and CSV for the new victim rules and the watermark (only the derived list above and the `r_star_*` columns exist), and a re-simulation with the price fed back into the schedule.

## 6. Goal 5: LMSYS sampling robustness

### Question

The baseline headline, evict-largest regenerates 1.7-2.2x the tokens of evict-newest, came from one 500-conversation sample. Is it a property of the shard, and how much does it depend on the language, model and turn mix?

### Method

- The local shard (`train-00000-of-00006`) is read in a seeded random order and turned into lengths with the same rules as `scripts/extract_lmsys_lengths.py` (GPT-2 tokens, context cap 2048). The first 30,000 usable conversations form the pool (`--pool-size`; shuffle seed 759).
- "All conversations": 20 disjoint samples of 500. Sample 0 is `traces/lmsys_500.csv` row for row, so only samples 1-19 are new evidence; every statistic is given with and without it.
- Groups: the pool is split by one attribute and each group is cut into disjoint samples of 500 (at most 20): most common language / other languages, most common model / other models, single-turn / multi-turn. Labels are generic; no language or model name, ID or text is written anywhere. "Most common" is by row count over the whole shard.
- Each sample is replayed in simulation at rate 0.25, arrival seed 1, `--fit-pages 128`, pools 256, 512 and 1024, under evict-newest and evict-largest. (The plan named pools 128, 512 and 1024 and also evict-smallest; pool 256 replaced 128 and evict-smallest was not replayed.) The script first checks that it reproduces the committed `lmsys_500` rows at pool 512.
- Ratio = regenerated tokens under largest / under newest, per sample. sd uses n - 1.

### Results

Figure: `fig_s5_lmsys_spread.png`. Numbers from `lmsys_groups.csv` and `lmsys_paired.csv`.

"All conversations", ratio largest / newest:

| Pool | Sample 0 (`lmsys_500`) | 19 new samples: mean | sd | min-max | Largest > newest in | All 20: mean (sd) |
|---|---|---|---|---|---|---|
| 256 | 1.936 | 2.109 | 0.277 | 1.697-2.641 | 19 of 19 | 2.101 (0.273) |
| 512 | 1.844 | 2.171 | 0.260 | 1.680-2.711 | 19 of 19 | 2.155 (0.264) |
| 1024 | 2.248 | 2.123 | 0.304 | 1.408-2.614 | 19 of 19 | 2.129 (0.297) |

Groups without sample 0: mean (sd; min-max) of the ratio over n samples, and mean pages per request:

| Group | n | Pages per request | Pool 256 | Pool 512 | Pool 1024 |
|---|---|---|---|---|---|
| most common language | 19 | 28.88 | 2.267 (0.272; 1.826-2.743) | 2.344 (0.253; 1.890-2.765) | 2.726 (0.355; 2.162-3.544) |
| other languages | 12 | 39.49 | 1.673 (0.223; 1.437-2.077) | 1.897 (0.163; 1.655-2.192) | 1.968 (0.304; 1.497-2.657) |
| most common model | 19 | 36.00 | 1.903 (0.154; 1.581-2.170) | 2.144 (0.220; 1.839-2.565) | 2.105 (0.299; 1.709-2.686) |
| other models | 19 | 26.47 | 2.270 (0.174; 2.023-2.558) | 2.429 (0.339; 1.658-3.023) | 2.613 (0.390; 2.030-3.530) |
| single-turn | 19 | 20.74 | 1.827 (0.185; 1.503-2.176) | 2.080 (0.265; 1.643-2.583) | 2.508 (0.485; 1.980-3.531) |
| multi-turn | 18 | 52.37 | 2.013 (0.183; 1.682-2.380) | 2.116 (0.142; 1.863-2.353) | 2.277 (0.266; 1.784-2.724) |

The figure draws the group columns with sample 0 included (n = 20, 13 and 19), so its group means differ slightly from this table (for example 2.262 against 2.267 for the most common language at pool 256).

Evict-largest regenerates more than evict-newest in every sample of every group at every pool.

Change of the ratio from pool 256 to pool 1024, per sample (paired), all samples: "all conversations" +0.028 +/- 0.106 (sem), up in 10 of 20; single-turn +0.677 +/- 0.105, up in 19 of 20; most common language +0.443 +/- 0.089, up in 17 of 20; multi-turn +0.245 +/- 0.074, up in 12 of 19. Without sample 0 the "all" change is +0.013 +/- 0.111. The correlation between a sample's ratios at two pools is -0.07 (256 and 512), 0.09 (512 and 1024) and -0.39 (256 and 1024).

Arrival-seed spread on one sample. Goal 1 replayed `lmsys_500` (sample 0) with 10 arrival seeds at the same rate. The largest / newest ratio per seed (derived here from the per-run sweep summary of job 9287364):

| Pool | Mean over 10 arrival seeds | sd | min-max | Seed 1 (the value used above) | sd over the 19 new samples at seed 1 |
|---|---|---|---|---|---|
| 256 | 1.803 | 0.099 | 1.725-1.955 | 1.936 | 0.277 |
| 512 | 2.092 | 0.249 | 1.793-2.435 | 1.844 | 0.260 |
| 1024 | 2.021 | 0.144 | 1.831-2.248 | 2.248 | 0.304 |

### Interpretation

- **The direction is a property of the shard, not of one sample.** Evict-largest regenerates more in every sample.
- **The baseline range understated the spread.** "1.7-2.2x" was the range over pool sizes of one sample. Over 19 new samples the mean is 2.11-2.17 and single samples range from 1.41 to 2.71. For the report, "about 2.1x on average (sd about 0.3 over samples), between 1.4x and 2.7x for a single 500-request sample at one arrival seed" is the supported statement.
- **The spread mixes length sampling with schedule noise.** On `lmsys_500` alone, 10 arrival seeds move the ratio with an sd of 0.10, 0.25 and 0.14 at pools 256, 512 and 1024, against 0.26-0.30 across 19 samples at one seed. Sample spread exceeds arrival spread at pools 256 and 1024 and about equals it at 512. A sample's ratio at one seed is therefore not a stable property of that sample: its ratios at different pools are uncorrelated, and the committed sample's 1.844 at pool 512 is the seed-1 value of a sample whose mean over seeds is 2.09. Over 10 seeds the committed sample's means are 1.80, 2.09 and 2.02, against 2.11, 2.17 and 2.12 for the new samples: lower by about one sample sd at pool 256 and within 0.1 at the other pools.
- **The mix matters at the level of a few tenths.** Group means range from 1.67 to 2.73 (single samples from 1.44 to 3.54). Conversations with the most common model are larger than the rest (36.0 against 26.5 pages per request) and have a lower ratio at every pool, so the model mix does shape the length distribution in this shard (descriptive only). Groups are not components of the "all" value: the ratio does not combine linearly (mixing an attribute's two groups by their pool share lands above the "all" mean in 6 of 9 cases and below in 3, using the samples without sample 0; 7 and 2 with all samples).
- **The overall ratio does not depend on the pool size within noise, but single samples move a lot** (paired sd 0.475 from pool 256 to 1024). Group ratios mostly rise with pool size; this is measured, not explained.
- **Prediction check.** The plan expected the direction to hold in every sample (it does) and the ratio to range roughly 1.5-2.5 (observed 1.41-2.71). Multi-turn conversations are larger as expected (52.4 against 20.7 pages per request). The plan's prediction that sample spread exceeds arrival-seed spread was tested only in part, with goal 1's 10 arrival seeds on one sample: it holds at pools 256 and 1024 (0.28 and 0.30 against 0.10 and 0.14) and not at pool 512 (0.26 against 0.25). The plan's design (10 arrival seeds on several samples) was not run.

### Caveats

- One shard of six. Every sample has one arrival draw (seed 1), so the sd over samples does not separate length variation from schedule variation; on one sample the arrival seed alone gives an sd of 0.10-0.25.
- Sample 0 equals `lmsys_500`; quote the without-sample-0 numbers as new evidence.
- Samples are disjoint only inside one set. Group sets overlap the "all" set and each other; do not average across sets.
- "Other languages" has 12-13 samples and multi-turn 18-19, because fewer than 10,000 pool members fall in those groups.
- Only newest and largest were replayed; evict-smallest, per-sample D, the unlimited-pool peak per sample and a cross-shard sample were not.
- One rate (0.25), which is an overload drain at these pools.

## 7. Goal 7: page-size waste

### Question

The project fixes 16-token pages without justification. How much memory does rounding up to whole pages waste at page sizes from 1 to 128 tokens?

### Method

Closed form from the trace files, no scheduler. A request with prompt p and output o holds p + j tokens at decode step j = 1..o and owns ceil((p + j) / P) pages of P tokens. Summed over all requests and steps:

- waste = allocated slots - used slots; **waste_pct = 100 x waste / allocated** (the share of allocated memory that holds no token).
- Per-request figures weight each request once; the pooled figure weights each request by its steps.
- Block-table entries: per request at completion, ceil((p + o) / P), and per running request in an average step.
- Extra peak memory against 1-token pages: peak page demand of a first-come-first-served schedule with an unlimited pool and at most 256 running requests. The synthetic traces use their own arrival column. LMSYS has none, so the script draws Poisson arrivals at 0.5 per step, seeds 1-5 (mean, with min and max).

### Results

Figure: `fig_s7_page_waste.png`. Numbers from `page_waste.csv`.

Pooled waste_pct (percent of allocated slots):

| Trace | P = 8 | P = 16 | P = 32 | P = 64 | P = 128 |
|---|---|---|---|---|---|
| `lmsys_500` | 0.62 | 1.33 | 2.71 | 5.35 | 10.28 |
| `lmsys_5000` | 0.64 | 1.37 | 2.78 | 5.49 | 10.55 |
| `synthetic_uniform` | 1.08 | 2.29 | 4.63 | 8.99 | 16.55 |
| `synthetic_mixed` | 0.49 | 1.05 | 2.15 | 4.25 | 8.14 |

`lmsys_500` in more detail:

| P (tokens) | Pooled waste (%) | Per-request median (%) | Per-request mean (%) | Table entries per request at completion | Table entries per running request per step | Extra peak memory vs P = 1 (%), mean (min-max over 5 seeds) |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 484.0 | 557.2 | 0 |
| 16 | 1.33 | 3.39 | 7.45 | 30.7 | 35.3 | 1.44 (1.34-1.51) |
| 64 | 5.35 | 12.63 | 20.33 | 8.1 | 9.2 | 6.26 (5.95-6.40) |
| 128 | 10.28 | 21.80 | 30.18 | 4.3 | 4.9 | 12.30 (11.95-12.60) |

### Interpretation

- **At 16 tokens the rounding waste is about 1.3% of allocated memory on LMSYS** and at most 2.3% on the project's traces. It roughly doubles with each doubling of the page size.
- **Smaller pages buy little memory and cost table length.** Going from 16 tokens to 1 would recover 1.3% of memory and make block tables 16x longer (30.7 to 484.0 entries per request at completion).
- **Most requests are short, so the typical request wastes more than the pool does.** The median request wastes 3.39% at 16 tokens and 12.63% at 64, but long requests dominate the memory.
- So 16 tokens sits where waste is already small and tables are still short. This is the memory side of the argument only. The plan cites the vLLM paper's block-size ablation (best at 16-128 tokens on ShareGPT and 16-32 on Alpaca; quoted from the plan, not re-checked here). That result includes kernel efficiency, which this arithmetic does not, so the two agree only in part.
- **Prediction check.** The plan's figures (1.35 / 5.7 / 11.5% at 16 / 64 / 128 tokens, medians 3.5% and 14.5%) used waste / used tokens. The same quantity is in the CSV (`waste_over_used_pct` 1.35 / 5.65 / 11.46; `req_median_over_used_pct` 3.51 / 14.45). This document quotes waste / allocated.

### Caveats

- Arithmetic only. It assumes no eviction. Kernel efficiency, which is what penalises small pages in real systems, was not measured; neither was the cost of longer block tables (the entries are reported).
- Stage B of the plan (evictions and regenerated tokens against page size at a fixed memory budget) was not done, so there is no evidence here that the waste turns into more evictions.
- For LMSYS, the absolute `peak_pages` use this script's own Poisson arrivals, not the replay's (4,042.2 here against 3,928.6 in the replay for `lmsys_500` at P = 16). Quote the extra-peak percentages, not the absolute pages. The synthetic peaks at P = 16 (1,704 and 2,249 pages) equal the replay's when it uses the traces' own arrivals.

## 8. Changes to the code

No kernel, layout or allocator code changed. Default behaviour is unchanged.

**Scheduler and replay** (`include/scheduler.h`, `src/scheduler.cpp`, `src/replay_main.cpp`; DESIGN.md sections 4, 6, 7):

| Flag | Effect |
|---|---|
| `--policy oldest\|smallest\|random\|maxrem\|minrem` | Five victim rules beside `newest` and `largest`. `maxrem` and `minrem` are oracle rules (they read the true output length). |
| `--policy-seed S` | Seed of the `random` rule (default 1), separate from `--page-seed`, so page placement never changes the schedule. |
| `--watermark F` | Admission reserve, W = ceil(F x pool) pages, 0 <= F < 1, default 0. With `--evict-on-admit` the head must free its need + W. |
| `--requests-csv F` | One row per request: `id, arrival, prompt_len, output_len, first_admit_step, finish_step, latency_steps, evictions, regen_tokens`. |

The summary CSV has three new columns at the end: `watermark`, `policy_seed`, `max_evictions_per_request`. Do not append new rows to a summary file started by an older build.

**Tests** (`tests/test_cpu.cpp`, 77 groups, 35 before):

- A hand-worked 6-request trace with a pool of 13 pages on which every rule picks a different victim; `random` with seeds 1, 2, 3.
- Hand-worked watermark traces, including one where W = 1 prevents an eviction that W = 0 causes, growth below W, and the limits on F.
- A differential test against an independent reference simulator: 7 rules x evict-on-admit on/off x F in {0, 0.01, 0.1} = 42 groups of 3,000 random traces each, comparing steps, per-request rows and the maximum evictions per request.
- Mutation checks (not part of the repository): the builder's five deliberately broken schedulers were all caught. The reviewer then planted 43 single-point mutants in `src/scheduler.cpp`; 41 were caught and 2 survived. One survivor allows F = 1 in the constructor. It behaves like the original on any non-empty trace, and it shows that the "F = 1 is refused" test passes for the wrong reason (the oversized-request check fires first). The other is named `W_skipped_when_batch_empty` in the review. Two of the caught mutants were caught only because the test binary aborted (an uncaught exception and a segfault), not by a failing check.
- Not unit-tested: the replay-side output (`--requests-csv` rows, the three new summary columns) and the command-line validation of the new flags. They are covered only by the regression gate and by the sweep.

**Regression gates:**

- All 32 rows of `results/replay_summary_9257438.0.csv` reproduce exactly with the new scheduler at default flags (14 count columns compared).
- The sweep script re-checks the 12 `lmsys_500` rows at the end of every run.
- GPU job 9286877: `make test` passed 77 of 77 CPU groups and 58 of 58 GPU groups on an H200.

**New files:** `chtc/stretch_splitk.sub`, `chtc/stretch_regcap.sub`, `chtc/stretch_sweep.sub` and their scripts in `chtc/jobs/`; `scripts/stretch_splitk.py`, `stretch_policies.py`, `stretch_price_regen.py`, `stretch_lmsys_samples.py`, `stretch_page_waste.py`; `traces/lmsys_5000.csv` (lengths only, 5000 requests, extractor seed 760).

## 9. Limitations and future work

Everything in the Limitations section of RESULTS.md still applies (synthetic KV data, one layer, not a serving system, no hardware counters). In addition:

- **Goals 1, 2, 4, 5 and 7 are simulation or arithmetic.** No GPU time was measured for the new victim rules or the watermark. Regeneration and first-admission prefill are unpriced in the schedule; goal 4 prices regeneration afterwards without re-simulating.
- **No prefill speed was measured**, so every break-even R* is a threshold, not a verdict.
- **The split-K rule and the per-kernel register cap are recommendations.** Neither is in the shipped code. The rule's first step failed out of sample and should be dropped or refitted before use.
- **The occupancy test is confounded.** Blocks per SM changed only together with register allocation, and hardware counters are still unavailable.
- **Test gaps** in the new scheduler code are listed in section 8.

Statements in RESULTS.md that this file supersedes (RESULTS.md itself was not edited):

- Limitations, "the occupancy explanation of split-K's paged advantage is not confirmed with counters or a register-limited rebuild". Proposed text: "A register-limited rebuild that gives both layouts 9 blocks per SM moves the median ratio from 0.905 to 0.989 (2 jobs), which supports the occupancy explanation for most of the gap. Occupancy could not be changed without changing register allocation, and hardware counters are still unavailable (STRETCH.md section 2)."
- "it regenerates 1.7-2.2x as many tokens" (LMSYS, evict-largest against evict-newest). Proposed addition: "Over 19 further 500-conversation samples of the same shard the ratio averages about 2.1 (sd about 0.3; 1.4-2.7 for one sample at one arrival seed), and evict-largest regenerates more in every sample (STRETCH.md section 6)."
- "Caution: completion time in steps charges nothing for regeneration." Proposed addition: "With regeneration priced as prefill at R tokens per decode step, evict-newest stays ahead of evict-largest on LMSYS at every R, and eviction at admission is never the best option. One synthetic configuration flips when R is above about 1,065 (STRETCH.md section 5)."
- Limitations, "One page size". Proposed addition: "Rounding to 16-token pages wastes 1.3% of allocated slots on the LMSYS trace, against 5.4% at 64 tokens and 10.3% at 128 (arithmetic only, STRETCH.md section 7)."

Not done from the plan:

| Item | Status |
|---|---|
| Goal 6, bursty and real arrivals on LMSYS lengths | Not done. Arrivals are Poisson throughout. |
| Goal 8, prefix reuse at page granularity | Not done. |
| Goal 9, swap microbenchmark (host-device page copies) | Not done. |
| Goal 3, shared-memory padding arm | Not done (optional). |
| Goal 3, extra out-of-sample draws (seeds 2-4, synthetic traces, batch 24, context 1536) | Not run. |
| Goal 4, swap against recompute; priced per-request latency | Not done. |
| Goal 4 phase 2, priced figure and CSV for the watermark and the new victim rules | Not done. Only the `r_star_*` columns and the derived list in section 5 exist. |
| Goal 1, LRU, least-progress and front-of-queue requeue | Not run (see the caveats of section 3). |
| Goal 5, arrival-seed variance on several samples; evict-smallest; per-sample D and unlimited-pool peak; a second shard | Not done. Arrival seeds exist for sample 0 only (from goal 1). |
| Goal 7 stage B, evictions against page size (`page_tokens` parameter) | Not done. |
| Sensitivity of goals 1-2 to `max_running`, head count and other rates | Not done. |

## 10. Figures and result files

Figures (`plots/stretch/`):

| File | Shows |
|---|---|
| `fig_s3_regcap.png` | Goal 3: paged/contiguous kernel-time ratio against blocks launched, per build; split-K and the optimized kernel as control |
| `fig_s3_rule.png` | Goal 3: time relative to the best variant for the optimized kernel, fixed chunk 128 and the rule; in sample and out of sample, both layouts. Fixed chunks 64 and 256 are in the CSV only |
| `fig_s1_policies_drain.png` | Goal 1, regime B: regenerated tokens against steps, one point per rule and pool |
| `fig_s1_policies_rho.png` | Goal 1, regimes A and C: wasted fraction and p95 latency against rho; hollow markers are not stationary |
| `fig_s2_watermark.png` | Goal 2: steps against regenerated tokens with F as the parameter, F = 0.01 circled |
| `fig_s4_priced.png` | Goal 4: priced completion time against R on LMSYS, break-evens marked |
| `fig_s5_lmsys_spread.png` | Goal 5: largest/newest ratio per sample and group at three pools; group columns include sample 0 |
| `fig_s7_page_waste.png` | Goal 7: empty share of allocated memory and extra peak memory against page size |

Result files (`results/stretch/`):

| File | Content |
|---|---|
| `splitk_ratio_summary.csv` | Goal 3: paged/contiguous ratio per build, kernel and placement, with registers and blocks per SM |
| `splitk_ratio.csv` | Goal 3: the same ratio per cell, with kernel times |
| `splitk_occupancy.csv` | Goal 3: registers, blocks per SM, capacity and spill entries per build and kernel |
| `splitk_rule.csv` | Goal 3: rule pick and scores per cell, and summary rows |
| `registers_<build>.txt` | Goal 3: `ptxas -v` register and spill counts per build |
| `stretch_gpu_<build>_<job>.csv`, `stretch_occupancy_<build>_<job>.csv` | Goal 3: raw benchmark and occupancy rows per build and job |
| `stretch_oos_splitk_<job>.csv`, `stretch_oos_mixed_<job>.csv` | Goal 3: raw out-of-sample rows |
| `policies_summary.csv` | Goal 1: one row per regime, trace, load, pool and rule (266 rows) |
| `watermark_summary.csv` | Goal 2: one row per workload, rule, pool and F (216 rows) |
| `price_breakeven.csv` | Goal 4: break-even table (18 rows) |
| `lmsys_samples.csv`, `lmsys_groups.csv`, `lmsys_paired.csv` | Goal 5: per sample, per group, and paired changes between pools |
| `page_waste.csv` | Goal 7: waste, table entries and peak memory per trace and page size (32 rows) |

The raw sweep outputs (per-run summary `sweep_summary_9287364.0.csv`, 4550 rows, and a 226 MB tarball of per-request CSVs) are not in the repository. They are in the group folder on CHTC, in `/staging/groups/ECE759_2026Fall_Group2/results-raw-stretch-20261205.tar.gz` (directory `stretch_sweep-20261205-191615/out_0/`), together with the raw outputs of every goal 3 job and GPU test job 9286877. `scripts/stretch_policies.py` looks for them by default in a `stretch-raw/sweep_local/` folder beside the repository, or takes `--summary` and `--requests`. `policies_summary.csv` and `watermark_summary.csv` were regenerated from the job's summary (their header comments name `sweep_summary_9287364.0.csv`); the data rows are identical to those from the local run.

## Notes for the author

(To be removed.)

This version was revised after three audits (numbers, conclusions, coverage; 33 findings, several of them duplicates). Every finding was checked against the CSVs, the per-run sweep summary, the scripts and the progress log.

**Audit findings not applied as proposed.** None was rejected outright. Six were applied in a changed form:

1. *Round R* in the tables to 2-3 significant figures.* Not done. The intro says numbers are quoted as they appear in the CSVs, and the tables must stay checkable against them. Instead section 4 has a spread table for R* and says to read the values to two significant figures.
2. *Capped-build speedup ranges.* The auditor's paged range for cap56 ("0.979-1.019 up to 4352 blocks except 0.880 at 2304") is not what `splitk_ratio.csv` gives: 1 x 4096 is 0.964 and 1 x 8192 is 0.935. Section 2 uses ranges I recomputed (0.979-1.019 up to 544 blocks, 0.880-1.011 from 1024 to 4352, 0.921-0.946 from 8192 up).
3. *"The gate's in-sample support comes from batch 64."* It comes from batches 32 and 64 (contiguous: both; paged: batch 64 only). Section 2 says so.
4. *"A rule without step 1 would have scored better (not re-scored)."* I re-scored it from the `chunk512` column: better in 6 of the 8 cells (1.000-1.017), unchanged in the two context-384 cells because step 3 also picks the optimized kernel there.
5. *vLLM ablation, LRU, least-progress and front-of-queue requeue.* Added, but marked as quoted from the plan or from the uncommitted prototype. I could not check the vLLM paper (no network in this task), and the prototype is not in the tree.
6. *Replacement text for RESULTS.md.* RESULTS.md was not edited (out of scope here). The proposed sentences are in section 9, so they survive when these notes are removed.

**To confirm before this goes into the report.**

1. **Numbers derived for this document that are in no CSV.** Each is marked "derived here". They are: capped-build time relative to the default build (table and per-cell ranges, section 2); the split of the split-K ratio by grid size, the large-batch control ranges and the no-gate rule scores (section 2); sd / mean over seeds and the small-request p95 counts (section 3); the equal-W saving table and the R* spread table (section 4); the victim-rule break-evens against evict-newest (section 5); the arrival-seed table for `lmsys_500` (section 6). Consider adding the ones you keep to the analysis scripts. The R* intervals are a percentile bootstrap (20,000 resamples of the 10 seeds, numpy `default_rng(0)`), rounded; they will move a little with another random seed.
2. **Sweep job.** I compared `sweep_summary_9287364.0.csv` with `sweep_summary_local.csv` directly: 4550 rows each, all 29 columns other than `gpu`, `job` and the five `*_ms` columns equal. `policies_summary.csv` and `watermark_summary.csv` have since been regenerated with `--summary sweep_summary_9287364.0.csv` (per-request CSVs from the identical local tarball); only their header line changed. The raw files are now in `results-raw-stretch-20261205.tar.gz` in the group folder.
3. **Spill attribution.** Which kernels spill in cap56 and cap48 comes from AGENT_LOG.md (called "the progress log" in the text), not from a file in the tree. `registers_<build>.txt` gives sizes and counts only. The counts in the table (2 lines / 4 instantiations, 6 lines / 15 instantiations) are from those files.
4. **Reproduce commands not run by me.** `bash chtc/submit.sh stretch_splitk -a NRUNS=3` (the real data came from two submissions of 1 and 2 runs; `submit.sh` forwards extra arguments to `condor_submit`), `bash chtc/submit.sh test`, and `make BUILD=build/local cpu` (the Makefile has `BUILD ?= build` and a `cpu` target that builds `$(BUILD)/replay_sim`).
5. **Job outcomes.** I did not verify jobs 9286877, 9268863, 9268876 or 9287002 myself (no CHTC access in this task). The 77/77 and 58/58 counts come from the task text and AGENT_LOG.md.
6. **0.905 against 0.906.** The default-build split-K median is 0.9054 in `splitk_ratio_summary.csv` (5 jobs). RESULTS.md says 0.906 for the 4 committed jobs (0.9060, row `committed`). Each build is quoted from its own CSV row.
7. **The 300-1,000 band.** It is the plan's figure (a reviewer's rough 300-900 for a 7B-class model), with no derivation. The plan asked for a derivation; there is none. Every "pays" or "does not pay" statement depends on it.
8. **Decide what to do with the rule's step 1.** The data say drop it or refit it (0 of 8 out of sample). A refit needs a new held-out grid. `fig_s3_rule.png` shows neither fixed chunk 64 nor 256, which are now part of the argument.
9. **Figures against text.** `fig_s2_watermark.png` labels F = 0.01 "vLLM default fraction"; vLLM's page count would be 2, 5 and 10, not 3, 6 and 11. `fig_s5_lmsys_spread.png` draws group columns with sample 0 (n = 20), the table without it (n = 19). Both are stated in the text; no figure was changed.
10. **Win counts.** Reports and the log quote smallest's regenerated-token wins as "113 of 120" (B) and "0/360" for largest. The CSV has 140 pairs in regime B, 20 of them ties from the two configurations that never evict, and 8 more ties in regime A. The text uses 380 pairs in all and 352 that are not ties.
11. **Plan against implementation, goal 2.** The plan specified absolute W in {2, ..., 128} pages, W = 0 when nothing is running, floor rounding as in vLLM, and no combination with `--evict-on-admit`. The code uses fractions F, ceil, refuses a pool that cannot hold the largest request plus W, and allows the combination. Section 4 states this.
12. **Goal 4 history.** The first-round goal 4 report said weighting "removes" the `synthetic_mixed` 1200 flip, called the `synthetic_uniform` flips "reproducible", and listed a weighted R* of 40,999.8 at `synthetic_mixed` 2000. The fixer withdrew all three; the text follows the fixer and the CSV.
13. **Regime labels.** `lmsys_500` pools 2048 and 4096 are labelled regime B although rho is 0.94 and 0.47. The CSV's label is kept and the caveats say so.
14. **"Oracle bounds".** DESIGN.md (frozen) and the code comments call `maxrem` and `minrem` oracle bounds. This file calls them oracle rules and explains why. Change DESIGN.md when it is unfrozen, or accept the difference.
15. **README.md** now has a short "Stretch work" section pointing here, and the three stretch submit commands.
