#!/usr/bin/env bash
# Full benchmarks: attention (GPU and CPU on the same node) and the eviction replay sweep.
# The correctness tests run first: no numbers from a broken build.
set -eu
make -j8 all > "$CPA_OUT/build.log" 2>&1 || { tail -40 "$CPA_OUT/build.log"; exit 1; }
make test > "$CPA_OUT/test.log" 2>&1 || { tail -40 "$CPA_OUT/test.log"; exit 1; }
tail -3 "$CPA_OUT/test.log"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 5 > "$CPA_OUT/gpu_clocks.csv" &
smi=$!; trap 'kill $smi 2>/dev/null || true' EXIT

# 1040 and 2064 are multiples of 16 but not powers of two, to check that the
# contiguous-vs-paged difference is not an artefact of power-of-two strides.
build/bench_gpu --mode all --batches 1,8,32,64 --ctx 128,256,512,1024,1040,2048,2064,4096,8192 \
  --trace traces/lmsys_500.csv --reps 20 \
  --csv "$CPA_OUT/bench_gpu_$CPA_JOB.csv" --occupancy-csv "$CPA_OUT/occupancy_$CPA_JOB.csv"
build/bench_cpu --mode all --threads 8 --batches 1,8,32 --ctx 128,256,512,1024,2048 --reps 20 \
  --csv "$CPA_OUT/bench_cpu_$CPA_JOB.csv"

# Eviction study (required plot 3). Page use, evictions and regenerated tokens do not depend
# on the hardware; the GPU executor adds the scheduler / upload / generation / attention times.
# Every pool size of a trace uses the same --fit-pages, so all replay the same requests.
mkdir -p "$CPA_OUT/steps"
summary="$CPA_OUT/replay_summary_$CPA_JOB.csv"
replay() {  # trace fit pool policy [extra args...]
  local t=$1 fit=$2 pool=$3 pol=$4; shift 4
  build/replay --executor gpu --kernel splitk --trace "traces/$t.csv" --policy "$pol" \
    --pool-pages "$pool" --fit-pages "$fit" --summary-csv "$summary" "$@" >> "$CPA_OUT/replay.log"
}
sweep() {  # trace fit "pools" [extra args...]
  local t=$1 fit=$2 pools=$3; shift 3
  for pol in newest largest; do
    for p in $pools; do
      replay "$t" "$fit" "$p" "$pol" --steps-csv "$CPA_OUT/steps/${t}__${pol}__pool$p.csv" "$@"
    done
  done
}
sweep lmsys_500 128 "128 256 512 1024 2048 4096" --rate 0.25
sweep synthetic_uniform 256 "256 512 1024 2048"
sweep synthetic_mixed 400 "400 800 1200 2000"
# Ablations, summary rows only: eviction at admission, and fragmented page placement.
for p in 512 1024; do replay lmsys_500 128 "$p" largest --rate 0.25 --evict-on-admit; done
for pol in newest largest; do replay lmsys_500 128 512 "$pol" --rate 0.25 --placement shuffled; done
echo "replay sweep: $(grep -vc '^#' "$summary") summary rows (including the header)"
