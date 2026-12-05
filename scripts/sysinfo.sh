#!/usr/bin/env bash
# Print the hardware and software a run used. Every results folder keeps a copy.
section() { printf '\n== %s ==\n' "$1"; }
section date;   date -Is; hostname
section cpu;    lscpu
section cpu_limits
echo "nproc: $(nproc)"; grep -i cpus_allowed_list /proc/self/status
echo "loadavg: $(cat /proc/loadavg)"
[ -n "$_CONDOR_MACHINE_AD" ] && grep -E '^(Cpus|Memory|GPUs|AssignedGPUs|Machine) ' "$_CONDOR_MACHINE_AD"
section memory; free -h
section compilers
g++ --version | head -1; command -v nvcc >/dev/null && nvcc --version | tail -2
section tools
for t in make cmake python3 ncu nsys nvidia-smi; do printf '%-10s %s\n' "$t" "$(command -v $t || echo missing)"; done
if command -v nvidia-smi >/dev/null; then
  section gpu
  nvidia-smi --query-gpu=name,driver_version,memory.total,ecc.mode.current,mig.mode.current,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,persistence_mode --format=csv
  nvidia-smi
fi
true
