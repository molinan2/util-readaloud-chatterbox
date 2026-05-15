#!/usr/bin/env bash
#
# Slow down or speed up narration audio without changing pitch.
#
# Usage:
#   scripts/voice_tempo.sh input.wav [output.wav] [tempo]
#
# Defaults:
#   output.wav = input.tempo.wav
#   tempo      = 0.85
#
# A tempo below 1.0 slows the audio down. A tempo above 1.0 speeds it up.
# The default 0.85 makes speech about 15% slower.
#
# This uses FFmpeg's atempo filter, which preserves pitch. The audio is
# upsampled to 48 kHz before time-stretching and converted back to the input
# sample rate afterward with FFmpeg's high-quality SWR resampler.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 input.wav [output.wav] [tempo]"
  exit 1
fi

input_file="$1"
output_file="${2:-}"
tempo="${3:-0.85}"

if [[ ! -f "$input_file" ]]; then
  echo "Input file does not exist: $input_file"
  exit 1
fi

if [[ -z "$output_file" ]]; then
  input_dir="$(dirname "$input_file")"
  input_name="$(basename "$input_file")"
  input_stem="${input_name%.*}"
  output_file="$input_dir/${input_stem}.tempo.wav"
fi

if [[ "${output_file##*.}" != "wav" ]]; then
  echo "Output file must end with .wav"
  exit 1
fi

input_sample_rate="$(
  ffprobe -v error \
    -select_streams a:0 \
    -show_entries stream=sample_rate \
    -of default=noprint_wrappers=1:nokey=1 \
    "$input_file"
)"

mkdir -p "$(dirname "$output_file")"

ffmpeg -hide_banner -loglevel error -y \
  -i "$input_file" \
  -af "aresample=48000:filter_size=64:phase_shift=10:linear_interp=0:exact_rational=1:cutoff=0.97,atempo=${tempo},aresample=${input_sample_rate}:filter_size=64:phase_shift=10:linear_interp=0:exact_rational=1:cutoff=0.97" \
  -ar "$input_sample_rate" \
  -ac 1 \
  -c:a pcm_s16le \
  -rf64 auto \
  "$output_file"

echo "Generated $output_file (tempo ${tempo})"
