#!/usr/bin/env bash
set -euo pipefail
build=${1:-build}
dir=${2:-results/final/media}
mkdir -p "$dir"
for video in data/red-3.mp4 data/official/21_5m_B7.mp4; do
  stem=$(basename "$video" .mp4)
  "$build/rm27_video" "$video" "$dir/$stem.jsonl" --overlay "$dir/$stem.mp4"
  if command -v ffmpeg >/dev/null; then
    ffmpeg -nostdin -loglevel error -y -threads 2 -i "$dir/$stem.mp4" -an -threads 2 -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart "$dir/$stem.avc.mp4"
    mv "$dir/$stem.avc.mp4" "$dir/$stem.mp4"
  fi
done
