#!/usr/bin/env bash
# Stretch goals 1 and 2: victim rules and the admission watermark, simulation only (replay_sim).
#
# Load: D = mean over requests of sum_{j=1..output_len} ceil((prompt_len + j) / 16), from the
# trace file alone. rho = rate * D / pool, so rate = rho * pool / D.
#
# Goal 1, all 7 rules, arrival seeds 1..10 (random also uses --policy-seed = arrival seed):
#   B (overload drain): lmsys_500 at rate 0.25, fit 128, pools 128..4096;
#     synthetic_uniform at rate 0.5, fit 256, pools 256..2048;
#     synthetic_mixed at rate 0.4, fit 400, pools 400..2000.
#     --rate replaces the arrival column of the synthetic traces (their designed rates are used).
#   A (nominal load below capacity): lmsys_5000 at rho 0.5, 0.7, 0.85, 0.95, fit 128, pools 256..2048.
#     Some small-pool points still do not reach a steady state; the analysis flags them (half_ratio).
#   C (transient overload): lmsys_5000 at rho 1.1 and 1.5, same pools.
# Goal 2: --watermark F in {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2} x rules newest, largest,
#   smallest x pools 256, 512, 1024 x seeds 1..10, on lmsys_500 at rate 0.25 and lmsys_5000 at
#   rho 0.85 and 0.95, fit 128. The F = 0 points are the goal 1 runs (deduplicated by name).
#
# Every run writes its own summary and per-request CSV; at the end the summaries are joined into
# $CPA_OUT/sweep_summary_$CPA_JOB.csv and the per-request CSVs packed into
# $CPA_OUT/sweep_requests_$CPA_JOB.tar.gz. Then the lmsys_500 rows of the committed sweep
# (newest and largest, seed 1, F = 0) are checked against results/replay_summary_9257438.0.csv.
#
# Environment: CPA_OUT (required), CPA_JOB (default "local"), CPA_PARALLEL (default 8),
# CPA_REPLAY (a prebuilt replay_sim; if set, nothing is built or tested here), BUILD (build directory
# for make when CPA_REPLAY is unset; default build, as in the Makefile). Local run:
#   CPA_OUT=D:/.../stretch-raw/sweep_local CPA_JOB=local CPA_REPLAY=build/local/replay_sim.exe \
#     bash chtc/jobs/stretch_sweep.sh
set -eu
: "${CPA_OUT:?set CPA_OUT}"
CPA_JOB=${CPA_JOB:-local}
PAR=${CPA_PARALLEL:-8}
t_start=$(date +%s)
mkdir -p "$CPA_OUT"

if [ -z "${CPA_REPLAY:-}" ]; then
  BUILD=${BUILD:-build}
  make -j8 BUILD="$BUILD" cpu > "$CPA_OUT/build.log" 2>&1 || { tail -40 "$CPA_OUT/build.log"; exit 1; }
  "$BUILD"/test_cpu > "$CPA_OUT/test.log" 2>&1 || { echo "test_cpu FAILED"; tail -40 "$CPA_OUT/test.log"; exit 1; }
  echo "test_cpu: $(tail -1 "$CPA_OUT/test.log")"
  REPLAY=$BUILD/replay_sim
else
  REPLAY=$CPA_REPLAY
fi

SEEDS="1 2 3 4 5 6 7 8 9 10"
RULES="newest largest oldest smallest random maxrem minrem"
WM_RULES="newest largest smallest"
WM_F="0 0.005 0.01 0.02 0.03 0.05 0.1 0.2"
WM_POOLS="256 512 1024"

# ---- load per trace ----
declare -A D
for t in lmsys_500 lmsys_5000 synthetic_uniform synthetic_mixed; do
  D[$t]=$(awk -F, '/^#/ {next}
    /^id,/ {for (i = 1; i <= NF; i++) {if ($i == "prompt_len") p = i; if ($i == "output_len") o = i}; next}
    {s = 0; for (j = 1; j <= $o; j++) s += int(($p + j + 15) / 16); tot += s; n++}
    END {printf "%.3f", tot / n}' "traces/$t.csv")
  echo "load D($t) = ${D[$t]} pages x steps per request"
done
rate_for() { awk -v r="$1" -v p="$2" -v d="$3" 'BEGIN {printf "%.6g", r * p / d}'; }
wm_pages() { awk -v f="$1" -v p="$2" 'BEGIN {w = f * p - 1e-9; c = int(w); if (c < w) c++; if (c < 0) c = 0; print c}'; }

# ---- run list: one line per run, "name replay-args..." ----
RUNS="$CPA_OUT/runs"
rm -rf "$RUNS"
mkdir -p "$RUNS/sum" "$RUNS/req" "$RUNS/log"
list="$RUNS/runs_all.txt"
: > "$list"
add() {  # trace fit pool rate F "rules"
  local t=$1 fit=$2 pool=$3 rate=$4 F=$5 rules=$6 pol s extra
  for pol in $rules; do
    for s in $SEEDS; do
      extra=""
      [ "$pol" = random ] && extra=" --policy-seed $s"
      echo "${t}__rate${rate}__pool${pool}__${pol}__wm${F}__seed${s} --trace traces/$t.csv --policy $pol" \
        "--pool-pages $pool --fit-pages $fit --rate $rate --arrival-seed $s --watermark $F$extra" >> "$list"
    done
  done
}
echo "regime B: lmsys_500 rate 0.25 (rho = 0.25 * D / pool), synthetic_uniform rate 0.5, synthetic_mixed rate 0.4"
echo "          (synthetic arrivals are redrawn by --rate; the trace arrival column is not used)"
for p in 128 256 512 1024 2048 4096; do add lmsys_500 128 $p 0.25 0 "$RULES"; done
for p in 256 512 1024 2048; do add synthetic_uniform 256 $p 0.5 0 "$RULES"; done
for p in 400 800 1200 2000; do add synthetic_mixed 400 $p 0.4 0 "$RULES"; done
for rho in 0.5 0.7 0.85 0.95 1.1 1.5; do
  for p in 256 512 1024 2048; do
    r=$(rate_for $rho $p "${D[lmsys_5000]}")
    echo "regime $( [ "${rho%%.*}" = 0 ] && echo A || echo C ): lmsys_5000 rho $rho pool $p -> rate $r"
    add lmsys_5000 128 $p "$r" 0 "$RULES"
  done
done
for p in $WM_POOLS; do
  for F in $WM_F; do
    W=$(wm_pages $F $p)
    [ $((128 + W)) -le "$p" ] || { echo "watermark $F at pool $p: fit 128 + W $W > pool" >&2; exit 1; }
    add lmsys_500 128 $p 0.25 $F "$WM_RULES"
    for rho in 0.85 0.95; do add lmsys_5000 128 $p "$(rate_for $rho $p "${D[lmsys_5000]}")" $F "$WM_RULES"; done
  done
  echo "watermark pool $p: W = $(for F in $WM_F; do printf '%s ' "$(wm_pages $F $p)"; done)pages for F = $WM_F"
done
awk '!seen[$1]++' "$list" > "$RUNS/runs.txt"
n=$(wc -l < "$RUNS/runs.txt")
echo "$n runs ($(wc -l < "$list") listed, duplicates removed), $PAR in parallel, replay = $REPLAY"

# ---- run ----
run_one() {  # name args...
  local name=$1; shift
  if "$REPLAY" --executor sim "$@" --summary-csv "$RUNS/sum/$name.csv" --requests-csv "$RUNS/req/$name.csv" \
      > "$RUNS/log/$name.txt" 2>&1; then
    rm -f "$RUNS/log/$name.txt"
  else
    echo "FAILED: $name"; tail -3 "$RUNS/log/$name.txt"; return 1
  fi
}
export -f run_one
export REPLAY RUNS
t_runs=$(date +%s)
xargs -P "$PAR" -L 1 bash -c 'run_one "$@"' _ < "$RUNS/runs.txt" ||
  { echo "some runs failed; logs in $RUNS/log"; exit 1; }
echo "runs finished in $(( $(date +%s) - t_runs )) s"

# ---- join the summaries (run-list order, one header) ----
summary="$CPA_OUT/sweep_summary_$CPA_JOB.csv"
first="$RUNS/sum/$(head -1 "$RUNS/runs.txt" | cut -d' ' -f1).csv"
{
  echo "# sweep=stretch_sweep job=$CPA_JOB runs=$n (one row per run; args per run in runs.txt)"
  echo "# load_D: lmsys_500=${D[lmsys_500]} lmsys_5000=${D[lmsys_5000]} synthetic_uniform=${D[synthetic_uniform]} synthetic_mixed=${D[synthetic_mixed]}"
  echo "# fit_pages: lmsys_500=128 lmsys_5000=128 synthetic_uniform=256 synthetic_mixed=400"
  grep '^#' "$first" | grep -v -e '^# args=' -e '^# loadavg=' -e '^# date='
  echo "# date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  cut -d' ' -f1 "$RUNS/runs.txt" | sed "s|.*|$RUNS/sum/&.csv|" | xargs cat | awk '/^#/ {next} /^trace,/ {if (h++) next} {print}'
} > "$summary"
rows=$(grep -vc '^#' "$summary")
[ "$rows" -eq $((n + 1)) ] || { echo "summary has $rows lines, expected $((n + 1))"; exit 1; }
cp "$RUNS/runs.txt" "$CPA_OUT/runs_$CPA_JOB.txt"
tar --force-local -czf "$CPA_OUT/sweep_requests_$CPA_JOB.tar.gz" -C "$RUNS" req
echo "wrote $summary ($n rows) and sweep_requests_$CPA_JOB.tar.gz"
rm -rf "$RUNS"

# ---- regression check against the committed sweep ----
ref=results/replay_summary_9257438.0.csv
awk -F, '
  FNR == 1 {file++}
  /^#/ {next}
  /^trace,/ {delete c; for (i = 1; i <= NF; i++) c[$i] = i; next}
  {key = $c["pool_pages"] "/" $c["policy"]
   val = $c["evictions"] "," $c["regen_tokens"] "," $c["steps"] "," $c["admissions"] "," $c["mean_pages"]}
  file == 1 && $c["trace"] == "lmsys_500" && $c["evict_on_admit"] == 0 && $c["placement"] == "ordered" &&
    ($c["policy"] == "newest" || $c["policy"] == "largest") {want[key] = val}
  file == 2 && $c["trace"] == "lmsys_500" && $c["rate"] == "0.25" && $c["arrival_seed"] == 1 &&
    $c["watermark"] == "0" && (key in want) {got[key] = val}
  END {
    bad = 0; k = 0
    for (key in want) {k++; if (got[key] != want[key]) {bad++; print "MISMATCH " key ": committed " want[key] ", sweep " got[key]}}
    printf "regression check (lmsys_500, newest/largest, seed 1, F = 0; evictions, regen, steps, admissions, mean_pages): %d of %d rows match\n", k - bad, k
    exit (bad > 0 || k == 0)
  }' "$ref" "$summary" || { echo "regression check FAILED"; exit 1; }
echo "stretch sweep finished in $(( $(date +%s) - t_start )) s"
