#!/usr/bin/env bash
set -euo pipefail
# Example: taskset -c 2,4 bash scripts/release_perf.sh build-release replay
build=${1:-build-release}
tag=${2:-release}
bin=$build/rm27_bench
out=results/$tag/perf
mkdir -p "$out" reports
sha256sum "$bin" > "$out/binary.sha256"
run_bench(){
  local src="$1" id="$2"
  shift 2
  "$bin" "$src" --tag "$tag" --csv "$out/$id.csv" --raw "$out/$id.samples" --calls 10000 --warmup 300 --rounds 3 "$@"
}
run_bench data/red-3.mp4 matrix --all
run_bench data/official/21_5m_B7.mp4 blue --team blue --format all
run_bench data/official/21_5m_B7.mp4 blue_both --format all
run_bench data/red-3.mp4 offline --mode offline --format all
python3 benchmarks/analyze.py "$out"/{matrix,blue,blue_both,offline}.csv > "reports/$tag-timing.md"
