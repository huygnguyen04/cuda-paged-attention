#!/usr/bin/env bash
# Stretch goal 3: is split-K's paged advantage an occupancy effect?
# Builds the code twice: as usual, and with every kernel capped at 64 registers per thread
# (-maxrregcount=64), so the contiguous split-K kernel (68 registers) fits 8 blocks per SM
# like the paged one (63). Each build must pass the full test suite before it is measured.
# Then runs every benchmark mode with both builds, and an out-of-sample grid (batch sizes,
# contexts and chunk sizes never measured before) with the default build, to test a rule
# that picks the kernel and chunk size from the lengths alone.
set -eu
GEN="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=compute_80"
VERBOSE="nvcc -Xptxas -v"   # register and spill report for every kernel, kept in the build logs

build_and_test() {  # name build_dir extra_gencode_flags
  local name=$1 dir=$2 extra=$3
  make -j8 BUILD="$dir" NVCC="$VERBOSE" GENCODE="$GEN $extra" all > "$CPA_OUT/build_$name.log" 2>&1 ||
    { tail -40 "$CPA_OUT/build_$name.log"; exit 1; }
  grep -E "spill|Used [0-9]+ registers" "$CPA_OUT/build_$name.log" | sort | uniq -c | sort -rn > "$CPA_OUT/registers_$name.txt" || true
  make BUILD="$dir" GENCODE="$GEN $extra" test > "$CPA_OUT/test_$name.log" 2>&1 ||
    { echo "make test FAILED for the $name build"; tail -40 "$CPA_OUT/test_$name.log"; exit 1; }
  echo "$name build: $(tail -1 "$CPA_OUT/test_$name.log")"
}
build_and_test default build ""
build_and_test cap64 build_cap "-maxrregcount=64"
grep -h "spill" "$CPA_OUT/build_cap64.log" | grep -v " 0 bytes spill" | head -5 || true

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 5 > "$CPA_OUT/gpu_clocks.csv" &
smi=$!; trap 'kill $smi 2>/dev/null || true' EXIT

for b in default:build cap64:build_cap; do
  name=${b%%:*}; dir=${b#*:}
  "$dir/bench_gpu" --mode all --batches 1,8,32,64 --ctx 128,256,512,1024,1040,2048,2064,4096,8192 \
    --trace traces/lmsys_500.csv --reps 20 \
    --csv "$CPA_OUT/stretch_gpu_${name}_$CPA_JOB.csv" --occupancy-csv "$CPA_OUT/stretch_occupancy_${name}_$CPA_JOB.csv"
done

# Out of sample: none of these batch sizes, contexts or chunks 1024/2048 were in the committed runs.
build/bench_gpu --mode splitk --batches 2,4,16,48 --ctx 384,768,3072,6144 --chunks 64,128,256,512,1024,2048 \
  --reps 20 --csv "$CPA_OUT/stretch_oos_splitk_$CPA_JOB.csv"
build/bench_gpu --mode mixed --batches 2,4,16,48 --chunks 64,128,256,512,1024,2048 --trace traces/lmsys_500.csv \
  --reps 20 --csv "$CPA_OUT/stretch_oos_mixed_$CPA_JOB.csv"
echo "stretch split-K job finished"
