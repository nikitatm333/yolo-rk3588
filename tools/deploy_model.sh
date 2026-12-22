#!/usr/bin/env bash
# Кладёт готовую .rknn-модель в rootfs-оверлей BSP (board/diasom/overlay/root)
# и при --rebuild пересобирает rootfs.ext2 + SD-образ.
#
# Использование:
#   tools/deploy_model.sh models/yolo11n_i8.rknn
#   tools/deploy_model.sh models/yolo11n_i8.rknn --rebuild
#
# Переменные окружения (необязательно):
#   BSP_ROOT    — путь к bsp (по умолчанию /home/work/rockchip/macrogroup/bsp)
#   OUTPUT_DIR  — O=-каталог Buildroot (по умолчанию $BSP_ROOT/output/ds-rk35xx-evb)
#   OVERLAY_ROOT— каталог overlay/root (по умолчанию .../board/diasom/overlay/root)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BSP_ROOT="${BSP_ROOT:-/home/work/rockchip/macrogroup/bsp}"
OUTPUT_DIR="${OUTPUT_DIR:-$BSP_ROOT/output/ds-rk35xx-evb}"
OVERLAY_ROOT="${OVERLAY_ROOT:-$BSP_ROOT/buildroot/board/diasom/overlay/root}"

usage() {
	echo "Использование: $0 <model.rknn> [--rebuild]"
	exit 1
}

REBUILD=0
MODEL=""
for arg in "$@"; do
	case "$arg" in
	--rebuild) REBUILD=1 ;;
	-h|--help) usage ;;
	-*) echo "Неизвестный параметр: $arg" >&2; usage ;;
	*)
		if [ -n "$MODEL" ]; then
			echo "Лишний аргумент: $arg" >&2
			usage
		fi
		MODEL="$arg"
		;;
	esac
done

[ -n "$MODEL" ] || usage
[ -f "$MODEL" ] || { echo "Файл не найден: $MODEL" >&2; exit 1; }
case "$MODEL" in
*.rknn) ;;
*) echo "Предупреждение: $MODEL не похож на .rknn-модель" >&2 ;;
esac
[ -d "$OVERLAY_ROOT" ] || { echo "Не найден overlay: $OVERLAY_ROOT (проверьте BSP_ROOT)" >&2; exit 1; }

DEST="$OVERLAY_ROOT/$(basename "$MODEL")"
install -m 0644 "$MODEL" "$DEST"
echo "Модель установлена: $DEST"

if [ "$REBUILD" = 1 ]; then
	echo "==> Пересборка образа ($OUTPUT_DIR)"
	make -C "$OUTPUT_DIR"
	echo "Образ: $OUTPUT_DIR/images/ds-rk3588-btb-evb-sdcard.img"
	echo "Прошить: sudo $ROOT/tools/flash_sd.sh $OUTPUT_DIR/images/ds-rk3588-btb-evb-sdcard.img /dev/sdX"
else
	echo "Дальше:"
	echo "  make -C $OUTPUT_DIR"
	echo "  sudo $ROOT/tools/flash_sd.sh $OUTPUT_DIR/images/ds-rk3588-btb-evb-sdcard.img /dev/sdX"
fi
