#!/usr/bin/env bash
# ONNX -> RKNN (rknn-toolkit2 в docker).
#   ./convert.sh                            — единственный/дефолтный onnx из models/ -> .rknn (i8)
#   ./convert.sh yolo11n                    — models/yolo11n.onnx
#   ./convert.sh models/yolov8n.onnx fp     — fp16
#   ./convert.sh my.onnx i8 out/my.rknn     — свои пути
# env: RKNN_PLATFORM=rk3588 MEAN=0,0,0 STD=255,255,255
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="rknn-toolkit2:2.3.2"
PLATFORM="${RKNN_PLATFORM:-rk3588}"
MEAN="${RKNN_MEAN:-0,0,0}"
STD="${RKNN_STD:-255,255,255}"

[ -f "$ROOT/vendor/rknn-toolkit2/requirements_cp312-2.3.2.txt" ] || { echo "сначала ./download_packages.sh" >&2; exit 1; }
command -v docker >/dev/null || { echo "нет docker" >&2; exit 1; }

# resolve model
MODEL_ARG="${1:-}"
if [ -z "$MODEL_ARG" ]; then
	if [ -f "$ROOT/models/yolo11n.onnx" ]; then
		ONNX="$ROOT/models/yolo11n.onnx"
	else
		mapfile -t onnxes < <(find "$ROOT/models" -maxdepth 1 -name '*.onnx' | sort)
		[ "${#onnxes[@]}" -eq 1 ] || { echo "укажите onnx: в models/ найдено ${#onnxes[@]}" >&2; exit 1; }
		ONNX="${onnxes[0]}"
	fi
elif [ -f "$MODEL_ARG" ]; then
	ONNX="$MODEL_ARG"
elif [ -f "$ROOT/$MODEL_ARG" ]; then
	ONNX="$ROOT/$MODEL_ARG"
elif [ -f "$ROOT/models/$MODEL_ARG" ]; then
	ONNX="$ROOT/models/$MODEL_ARG"
elif [ -f "$ROOT/models/$MODEL_ARG.onnx" ]; then
	ONNX="$ROOT/models/$MODEL_ARG.onnx"
else
	echo "не найден onnx/пресет: $MODEL_ARG" >&2
	exit 1
fi
[ -s "$ONNX" ] || { echo "пустой/нет файла: $ONNX" >&2; exit 1; }

DTYPE="${2:-i8}"
case "$DTYPE" in i8|fp) ;; *) echo "dtype: i8 или fp" >&2; exit 1;; esac

base="$(basename "$ONNX" .onnx)"
OUT="${3:-$ROOT/models/${base}_${DTYPE}.rknn}"

ONNX_REL="$(realpath --relative-to="$ROOT" "$ONNX")"
OUT_REL="$(realpath --relative-to="$ROOT" "$OUT")"
case "$ONNX_REL$OUT_REL" in ..*) echo "файлы должны быть внутри $ROOT" >&2; exit 1;; esac

mkdir -p "$ROOT/out" "$(dirname "$OUT")"

CALIB_ARG=""
if [ "$DTYPE" = "i8" ]; then
	[ -f "$ROOT/datasets/calib.txt" ] || {
		find "$ROOT/datasets/images" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) \
			| sort | sed "s|^${ROOT}/||" > "$ROOT/datasets/calib.txt"
	}
	[ -s "$ROOT/datasets/calib.txt" ] || { echo "нет картинок для калибровки в datasets/images/" >&2; exit 1; }
	sed '/^[[:space:]]*$/d; s|^|/work/|' "$ROOT/datasets/calib.txt" > "$ROOT/out/calib-container.txt"
	CALIB_ARG="--dataset /work/out/calib-container.txt"
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
	echo "docker-образ $IMAGE не собран (соберите вручную из Dockerfile)" >&2
	exit 1
fi

echo "==> $ONNX_REL -> $OUT_REL ($DTYPE, $PLATFORM)"
docker run --rm -v "$ROOT":/work -w /work "$IMAGE" \
	python3 rknn_convert.py --onnx "$ONNX_REL" --output "$OUT_REL" \
	--platform "$PLATFORM" --dtype "$DTYPE" --mean "$MEAN" --std "$STD" $CALIB_ARG

docker run --rm -v "$ROOT":/work -w /work "$IMAGE" chown "$(id -u):$(id -g)" "$OUT_REL"

ls -lh "$OUT"
