#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BSP_ROOT="${BSP_ROOT:-/home/work/rockchip/macrogroup/bsp}"
OUTPUT_DIR="${OUTPUT_DIR:-$BSP_ROOT/output/ds-rk35xx-evb}"
SYSROOT="$OUTPUT_DIR/host/aarch64-buildroot-linux-gnu/sysroot"
CXX="$OUTPUT_DIR/host/bin/aarch64-buildroot-linux-gnu-g++"
PKG_CONFIG="$OUTPUT_DIR/host/bin/pkg-config"

[ -x "$CXX" ] || { echo "cross compiler not found: $CXX" >&2; exit 1; }
[ -d "$SYSROOT" ] || { echo "sysroot not found: $SYSROOT" >&2; exit 1; }
[ -f "$ROOT/vendor/rknn-runtime/rknn_api.h" ] || { echo "run ./download_packages.sh first" >&2; exit 1; }

export PKG_CONFIG_SYSROOT_DIR="$SYSROOT"
export PKG_CONFIG_LIBDIR="$SYSROOT/usr/lib/pkgconfig:$SYSROOT/usr/share/pkgconfig"
export PKG_CONFIG_PATH="$PKG_CONFIG_LIBDIR"

MODULES="opencv4 gstreamer-1.0 gstreamer-app-1.0"
"$PKG_CONFIG" --exists $MODULES || { echo "missing pkg-config modules: $MODULES" >&2; exit 1; }

read -r -a CFLAGS <<< "$("$PKG_CONFIG" --cflags $MODULES)"
read -r -a LIBS <<< "$("$PKG_CONFIG" --libs $MODULES)"

mkdir -p "$ROOT/out"
OUT="$ROOT/out/yolo_live"

"$CXX" --sysroot="$SYSROOT" -std=c++17 -O2 -g -rdynamic -pthread \
	-I"$ROOT/vendor/rknn-runtime" \
	"${CFLAGS[@]}" \
	"$ROOT/board/yolo_live.cpp" \
	-L"$ROOT/vendor/rknn-runtime" -lrknnrt \
	"${LIBS[@]}" \
	-Wl,-rpath-link,"$SYSROOT/usr/lib" \
	-o "$OUT"

echo "built: $OUT"
ls -lh "$OUT"
