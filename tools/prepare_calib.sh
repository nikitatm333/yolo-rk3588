#!/usr/bin/env bash
# Prepare calibration frames for RKNN INT8 quantization.
# - accepts one or more source dirs (default: datasets/calib_cam)
# - creates 640x640 letterboxed copies (114 gray pad, same as yolo_live)
# - writes datasets/calib.txt
# Optional: HOLDOUT_EVERY=N copies every Nth image to datasets/val_cam/
#           and excludes it from calibration.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/datasets/images/calib_mix"
VAL="$ROOT/datasets/val_cam"
CALIB="$ROOT/datasets/calib.txt"
HOLDOUT_EVERY="${HOLDOUT_EVERY:-0}"

if [ "$#" -gt 0 ]; then
    SRCS=("$@")
else
    SRCS=("$ROOT/datasets/calib_cam")
fi

command -v convert >/dev/null || { echo "ImageMagick 'convert' not found" >&2; exit 1; }

files=()
for src in "${SRCS[@]}"; do
    [ -d "$src" ] || { echo "source dir not found: $src" >&2; exit 1; }
    while IFS= read -r f; do
        files+=("$f")
    done < <(find "$src" -maxdepth 1 -type f \
        \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort)
done
[ "${#files[@]}" -gt 0 ] || { echo "no images found" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
if [ "$HOLDOUT_EVERY" -gt 0 ]; then
    rm -rf "$VAL"
    mkdir -p "$VAL"
fi

: > "$CALIB"
i=0
ncal=0
nval=0
for f in "${files[@]}"; do
    i=$((i + 1))
    srcdir="$(basename "$(dirname "$f")")"
    base="$(basename "${f%.*}")"
    name="${srcdir}__${base}"
    if [ "$HOLDOUT_EVERY" -gt 0 ] && [ $((i % HOLDOUT_EVERY)) -eq 0 ]; then
        cp -f "$f" "$VAL/${name}.jpg"
        nval=$((nval + 1))
        continue
    fi
    out="$OUT/${name}.jpg"
    # resize to fit 640x640 preserving aspect, center on gray 114 canvas
    convert "$f" -auto-orient -resize 640x640 \
        -background 'rgb(114,114,114)' -gravity center -extent 640x640 \
        -strip -quality 95 "$out"
    echo "datasets/images/calib_mix/$(basename "$out")" >> "$CALIB"
    ncal=$((ncal + 1))
done

echo "calibration images: $ncal -> $OUT"
echo "validation images:  $nval -> $VAL"
echo "list: $CALIB"
