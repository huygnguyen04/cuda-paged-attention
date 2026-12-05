#!/usr/bin/env bash
# Submit one experiment from the CHTC access point.
# Usage: bash chtc/submit.sh <experiment> [extra condor_submit args]
# Snapshots this source tree into ~/cpa-jobs/<run>/ and submits from there, because
# CHTC only accepts submissions from /home.
set -euo pipefail
exp=${1:?usage: submit.sh <experiment> [condor_submit args]}; shift
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$src/chtc/$exp.dag" ]; then kind=dag; elif [ -f "$src/chtc/$exp.sub" ]; then kind=sub
else echo "no chtc/$exp.sub or chtc/$exp.dag" >&2; exit 1; fi
run="$HOME/cpa-jobs/$exp-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run/logs"
tar czf "$run/src.tar.gz" -C "$(dirname "$src")" --exclude=.git --exclude=build \
  --exclude=logs --exclude=CLAUDE.md --exclude=plots --exclude='out_*' \
  --transform "s,^$(basename "$src"),cuda-paged-attention," "$(basename "$src")"
cp "$src/chtc/run_job.sh" "$src"/chtc/"$exp"*."sub" "$run/"
cd "$run"
if [ $kind = dag ]; then
  cp "$src/chtc/$exp.dag" .
  condor_submit_dag "$@" "$exp.dag"
else
  condor_submit "$@" "$exp.sub"
fi
echo "run directory: $run"
