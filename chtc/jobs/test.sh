#!/usr/bin/env bash
# Build and run every test, then check that each benchmark program works on small sizes.
set -eu
make -j8 all 2>&1 | tee "$CPA_OUT/build.log" | grep -E 'warning|error|Error' || true
[ -x build/test_gpu ] && [ -x build/replay ] || { tail -40 "$CPA_OUT/build.log"; exit 1; }
make test
build/bench_gpu --mode all --quick --trace traces/lmsys_500.csv --csv "$CPA_OUT/quick_bench_gpu.csv" \
  --occupancy-csv "$CPA_OUT/quick_occupancy.csv"
build/bench_cpu --mode all --quick --threads 8 --csv "$CPA_OUT/quick_bench_cpu.csv"
echo "ALL CHECKS PASSED"
