#!/usr/bin/env bash
# Demo, plot part: combine the committed results with the demo replay and redraw every figure.
set -eu
export PYTHONUSERBASE="$PWD/.pyuser"  # HOME may not be writable inside the container
python3 -m pip install --user --quiet --disable-pip-version-check numpy pandas matplotlib
res="$PWD/demo_results"
mkdir -p "$res/steps"
cp results/*.csv "$res/" 2>/dev/null || true
cp results/steps/*.csv "$res/steps/" 2>/dev/null || true
cp ../out_gpu/replay_summary_demo.csv "$res/"
cp ../out_gpu/steps/*.csv "$res/steps/"
python3 scripts/plot_results.py --results "$res" --plots "$CPA_OUT/plots"
ls -l "$CPA_OUT/plots"
