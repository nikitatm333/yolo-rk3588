#!/usr/bin/env bash
# Качает rknn-toolkit2/runtime и модели.
#   ./download_packages.sh            — toolkit + yolo11n
#   ./download_packages.sh yolov8n    — toolkit + модель из models.conf
#   ./download_packages.sh URL.onnx   — toolkit + произвольный ONNX по URL
# Можно передать несколько моделей.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$ROOT/models"
DATASETS_DIR="$ROOT/datasets"
IMAGES_DIR="$DATASETS_DIR/images"
VENDOR_DIR="$ROOT/vendor"
TOOLKIT_DIR="$VENDOR_DIR/rknn-toolkit2"
RUNTIME_DIR="$VENDOR_DIR/rknn-runtime"
PRESETS="$ROOT/models.conf"

mkdir -p "$MODELS_DIR" "$IMAGES_DIR" "$TOOLKIT_DIR" "$RUNTIME_DIR"

fetch() {
	local url="$1" dest="$2"
	if [ -s "$dest" ]; then
		echo "[skip] $dest"
		return 0
	fi
	echo "[get ] $url"
	curl -fSL --retry 3 --retry-delay 2 --connect-timeout 20 -o "$dest.part" "$url"
	[ -s "$dest.part" ] || { echo "пустой файл: $dest" >&2; rm -f "$dest.part"; return 1; }
	mv "$dest.part" "$dest"
}

RKNN_TAG="v2.3.2"
RKNN_RAW="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/${RKNN_TAG}"
ZOO_RAW="https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main"
WHEEL="rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"

download_model() {
	local spec="$1" url name dest
	if [[ "$spec" =~ ^https?:// ]]; then
		url="$spec"
		name="$(basename "${spec%%\?*}")"
		dest="$MODELS_DIR/$name"
	elif [ -f "$ROOT/$spec" ] || [ -f "$MODELS_DIR/$spec" ] || [ -f "$MODELS_DIR/$spec.onnx" ]; then
		echo "[skip] $spec уже есть"
		return 0
	else
		name="$spec"
		url="$(awk -v n="$name" '$1==n {print $2; exit}' "$PRESETS")"
		[ -n "$url" ] || { echo "неизвестная модель '$name' (см. $PRESETS)" >&2; return 1; }
		dest="$MODELS_DIR/${name}.onnx"
	fi
	fetch "$url" "$dest"
}

for spec in "${@:-yolo11n}"; do
	download_model "$spec"
done

fetch "$ZOO_RAW/examples/yolo11/model/bus.jpg" "$IMAGES_DIR/bus.jpg"
fetch "$ZOO_RAW/examples/yolo11/model/coco_80_labels_list.txt" "$DATASETS_DIR/coco_80_labels_list.txt"

echo "==> rknn-toolkit2 2.3.2"
fetch "${RKNN_RAW}/rknn-toolkit2/packages/x86_64/${WHEEL}" "$TOOLKIT_DIR/${WHEEL}"
fetch "${RKNN_RAW}/rknn-toolkit2/packages/x86_64/requirements_cp312-2.3.2.txt" "$TOOLKIT_DIR/requirements_cp312-2.3.2.txt"

echo "==> runtime для платы"
fetch "${RKNN_RAW}/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" "$RUNTIME_DIR/librknnrt.so"
fetch "${RKNN_RAW}/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h" "$RUNTIME_DIR/rknn_api.h"
fetch "${RKNN_RAW}/rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h" "$RUNTIME_DIR/rknn_matmul_api.h"

if [ ! -f "$DATASETS_DIR/calib.txt" ]; then
	find "$IMAGES_DIR" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) \
		| sort | sed "s|^${ROOT}/||" > "$DATASETS_DIR/calib.txt"
fi
