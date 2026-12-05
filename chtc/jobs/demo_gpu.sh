#!/usr/bin/env bash
# Demo, GPU part: replay traces/demo.csv in a 60-page pool (15 MiB) under both eviction
# policies and print every admission, eviction and readmission with the memory in use.
set -eu
make -j4 build/replay > "$CPA_OUT/build.log" 2>&1 || { tail -40 "$CPA_OUT/build.log"; exit 1; }
mkdir -p "$CPA_OUT/steps"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
for policy in newest largest; do
  echo
  echo "================ policy: evict-$policy ================"
  build/replay --trace traces/demo.csv --policy "$policy" --pool-pages 60 --kernel splitk --log-every 25 \
    --steps-csv "$CPA_OUT/steps/demo__${policy}__pool60.csv" --summary-csv "$CPA_OUT/replay_summary_demo.csv"
done
echo
echo "GPU memory at the end (the replay frees its pool on exit):"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
