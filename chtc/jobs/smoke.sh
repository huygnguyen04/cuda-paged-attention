#!/usr/bin/env bash
# Toolchain smoke test: build and run one tiny CUDA program, then try the profiler.
set -eu
cat "$CPA_OUT/sysinfo.txt"
mkdir -p build
nvcc -std=c++17 -O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80 \
  -Xcompiler "-Wall -fopenmp -mavx2 -mfma -mf16c" tests/smoke.cu -o build/smoke -lgomp
OMP_NUM_THREADS=2 build/smoke
echo "== profiler =="
if command -v ncu >/dev/null; then
  ncu --version || true
  ncu --section Occupancy --section SpeedOfLight build/smoke || echo "ncu failed (exit $?)"
else
  echo "ncu missing"; find / -name 'ncu*' -not -path '/proc/*' 2>/dev/null | head || true
fi
echo "== network and python =="
command -v python3 || echo "no python3"
