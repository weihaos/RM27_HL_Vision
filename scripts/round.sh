#!/usr/bin/env bash
set -euo pipefail
id=${1:?experiment ID}
dir=results/$id
mkdir -p "$dir"
git rev-parse HEAD > "$dir/commit.txt"
for f in red-3 syn27 syn2701 official/21_5m_B7 official/11_5m_R7; do
  ext=mp4
  [[ $f != syn* ]] || ext=avi
  v="data/$f.$ext"
  dst="$dir/${f##*/}"
  build/rm27_video "$v" "$dst.jsonl"
  if [[ $f != official/* ]]; then
    python3 tools/evaluate.py "data/$f.json" "$dst.jsonl" -o "$dst.json"
  fi
done
taskset -c 2 build/rm27_bench data/red-3.mp4 --csv "$dir/speed.csv" --tag "$id"
python3 tools/diagnose.py "$dir" > "$dir/video_stats.json"
python3 tools/evaluate.py labels/dev "$dir" -o "$dir/far.json"
python3 tools/devset.py "$dir"
python3 tools/devset.py "$dir" --refs
python3 tools/devset.py "$dir" --split wide
