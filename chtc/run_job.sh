#!/usr/bin/env bash
# HTCondor executable: unpack the source, record the machine, run one experiment.
# Usage: run_job.sh <experiment> <process>
set -u
exp=$1; proc=$2
export CPA_OUT="$PWD/out_$proc" CPA_PROC="$proc"
# cluster.process, recorded in every results file so independent runs can be told apart
CPA_JOB=$(awk '$1=="ClusterId"{c=$3} $1=="ProcId"{p=$3} END{print c "." p}' "${_CONDOR_JOB_AD:-/dev/null}")
export CPA_JOB
CPA_GPU_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
CPA_CUDA_VERSION=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p')
export CPA_GPU_DRIVER="${CPA_GPU_DRIVER:-none}" CPA_CUDA_VERSION="${CPA_CUDA_VERSION:-none}"
mkdir -p "$CPA_OUT"          # created first so output transfer never fails
export HOME="${HOME:-$PWD}" TMPDIR="${TMPDIR:-$PWD}"
tar xzf src.tar.gz || exit 2
cd cuda-paged-attention || exit 2
bash scripts/sysinfo.sh > "$CPA_OUT/sysinfo.txt" 2>&1
bash "chtc/jobs/$exp.sh" 2>&1 | tee "$CPA_OUT/run.log"
rc=${PIPESTATUS[0]}
echo "experiment=$exp process=$proc exit=$rc" | tee "$CPA_OUT/status.txt"
exit "$rc"
