#!/usr/bin/env bash
# Historical implementation + current sequential decoder. No test or supplement sources.
set -euo pipefail
mkdir -p build-history
for id in "$@"; do
  [[ $id =~ ^E(0[1-9]|1[0-9]|20)$ ]] || exit 2
  rev=$(cat "results/$id/commit.txt")
  src=build-history/$id/src
  bin=build-history/$id/bin
  out=build-history/$id/metrics
  mkdir -p "$src" "$out"
  git archive "$rev" | tar -x -C "$src"
  cmake -S "$src" -B "$bin" -DCMAKE_BUILD_TYPE=Release -DRM27_NATIVE=ON -DRM27_LTO=ON
  cmake --build "$bin" -j2
  if ! ctest --test-dir "$bin" --output-on-failure;then
    [[ $id == E14 ]] || exit 1
    echo 'Known E14 raw regression. Exclude from selection.' >&2
  fi
  formats=(bgr)
  if [[ $id == E11 ]];then formats+=(bayer);elif [[ $id > E11 && $id < E18 ]];then formats=(bayer);fi
  for fmt in "${formats[@]}";do
    args=()
    suffix=
    if [[ $fmt == bayer ]];then args=(--bayer);suffix=_bayer;fi
    for split in dev wide more;do
      python3 tools/devset.py "$out" --split "$split" --exe "$bin/rm27_video" "${args[@]}"
    done
    python3 tools/devset.py "$out" --refs --exe "$bin/rm27_video" "${args[@]}"
    "$bin/rm27_video" data/red-3.mp4 "$out/red-3$suffix.jsonl" "${args[@]}"
    python3 tools/evaluate.py data/red-3.json "$out/red-3$suffix.jsonl" -o "$out/red-3$suffix.json"
    taskset -c "${CPU:-8}" "$bin/rm27_bench" data/red-3.mp4 --tag "$id" --format "$fmt" --csv "$out/controlled_$fmt.csv"
  done
done
