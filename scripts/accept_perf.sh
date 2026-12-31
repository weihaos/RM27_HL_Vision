#!/usr/bin/env bash
set -euo pipefail
# The parent taskset limits both the calling thread and OpenCV's internal workers.
dir=results/final/perf
mkdir -p "$dir"
bench=build/rm27_bench
if [[ -x build-e11/rm27_bench ]]; then bench=build-e11/rm27_bench; fi
run_bench() {
  local video=$1 csv=$2
  shift 2
  "$bench" "$video" --csv "$dir/$csv.csv" --tag E11 --calls 10000 --rounds 3 --warmup 300 "$@"
}
run_bench data/red-3.mp4 matrix --all
run_bench data/official/21_5m_B7.mp4 blue --team blue --format all
run_bench data/official/21_5m_B7.mp4 blue_both --format all
run_bench data/red-3.mp4 offline --mode offline --format all
python3 benchmarks/analyze.py "$dir"/{matrix,blue,blue_both,offline}.csv > reports/timing.md
