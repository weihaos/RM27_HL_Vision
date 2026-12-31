#!/usr/bin/env bash
set -euo pipefail
build=${1:-build-release}
out=results/${2:-release}/perf
mkdir -p "$out"
for src in data/red-3.mp4 data/official/21_5m_B7.mp4;do
 n=898
 if [[ $src = data/official/* ]];then n=746; fi
 dst=$out/long_$(basename "$src" .mp4)
 "$build/rm27_bench" "$src" --tag "${2:-release}" --pool "$n" --format all --csv "$dst.csv" --raw "$dst.samples"
done
