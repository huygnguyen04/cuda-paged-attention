#!/usr/bin/env bash
# Full attention benchmarks. The correctness tests run first: no numbers from a broken build.
set -eu
make -j16 all > "$CPA_OUT/build.log" 2>&1 || { tail -40 "$CPA_OUT/build.log"; exit 1; }
make test > "$CPA_OUT/test.log" 2>&1 || { tail -40 "$CPA_OUT/test.log"; exit 1; }
tail -3 "$CPA_OUT/test.log"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 5 > "$CPA_OUT/gpu_clocks.csv" &
smi=$!; trap 'kill $smi 2>/dev/null || true' EXIT
build/bench_gpu --mode all --batches 1,8,32,64 --ctx 128,256,512,1024,2048,4096,8192 \
  --trace traces/lmsys_500.csv --reps 20 \
  --csv "$CPA_OUT/bench_gpu_$CPA_JOB.csv" --occupancy-csv "$CPA_OUT/occupancy_$CPA_JOB.csv"
build/bench_cpu --mode all --threads 16 --batches 1,8,32 --ctx 128,256,512,1024,2048 --reps 20 \
  --csv "$CPA_OUT/bench_cpu_$CPA_JOB.csv"
