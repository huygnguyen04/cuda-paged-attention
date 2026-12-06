#!/usr/bin/env bash
# Stretch goal 3, follow-up: register caps that give both layouts the same occupancy.
# The 64-register cap (stretch_splitk) left split-K unequal: contiguous 62 registers / 8 blocks
# per SM, paged 56 / 9. A cap of 56 should put both at 9 blocks per SM, and 48 at 10, if they
# fit without spilling. Builds the default code plus one build per cap in CPA_CAPS
# (default "56 48"), runs the full test suite on each, and measures every benchmark mode with
# every build that passes. A build that fails its tests stops the job; spills are reported in
# registers_<name>.txt and the build log, and judged afterwards.
set -eu
GEN="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=compute_80"
VERBOSE="nvcc -Xptxas -v"   # register and spill report for every kernel, kept in the build logs
CAPS=${CPA_CAPS:-56 48}

build_and_test() {  # name build_dir extra_gencode_flags
  local name=$1 dir=$2 extra=$3
  make -j8 BUILD="$dir" NVCC="$VERBOSE" GENCODE="$GEN $extra" all > "$CPA_OUT/build_$name.log" 2>&1 ||
    { tail -40 "$CPA_OUT/build_$name.log"; exit 1; }
  grep -E "spill|Used [0-9]+ registers" "$CPA_OUT/build_$name.log" | sort | uniq -c | sort -rn > "$CPA_OUT/registers_$name.txt" || true
  make BUILD="$dir" GENCODE="$GEN $extra" test > "$CPA_OUT/test_$name.log" 2>&1 ||
    { echo "make test FAILED for the $name build"; tail -40 "$CPA_OUT/test_$name.log"; exit 1; }
  echo "$name build: $(tail -1 "$CPA_OUT/test_$name.log")"
  grep -h "spill" "$CPA_OUT/build_$name.log" | grep -v " 0 bytes spill" | sort -u | head -5 || true
}
builds="default:build"
build_and_test default build ""
for c in $CAPS; do
  build_and_test "cap$c" "build_cap$c" "-maxrregcount=$c"
  builds="$builds cap$c:build_cap$c"
done

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 5 > "$CPA_OUT/gpu_clocks.csv" &
smi=$!; trap 'kill $smi 2>/dev/null || true' EXIT

for b in $builds; do
  name=${b%%:*}; dir=${b#*:}
  "$dir/bench_gpu" --mode all --batches 1,8,32,64 --ctx 128,256,512,1024,1040,2048,2064,4096,8192 \
    --trace traces/lmsys_500.csv --reps 20 \
    --csv "$CPA_OUT/stretch_gpu_${name}_$CPA_JOB.csv" --occupancy-csv "$CPA_OUT/stretch_occupancy_${name}_$CPA_JOB.csv"
done
echo "stretch register-cap job finished"
