#!/usr/bin/env bash
# Безопасная запись SD-образа на microSD. Запускать через sudo.
#
# Использование:
#   sudo tools/flash_sd.sh <image.img> /dev/sdX
#
# Делает: снимает маунты, wipefs, затирает начало и хвост носителя,
# пишет образ с fsync, сверяет по md5 весь записанный объём, eject.
set -euo pipefail

die() { echo "ОСТАНОВ: $*" >&2; exit 1; }

[ $# -eq 2 ] || { echo "Использование: $0 <image.img> /dev/sdX" >&2; exit 1; }
[ "$(id -u)" = "0" ] || die "запустите через sudo"
IMG="$(realpath -- "$1")"
DEV="$2"
[ -f "$IMG" ] || die "образ не найден: $IMG"
[ -b "$DEV" ] || die "$DEV не блочное устройство"

NAME="$(basename "$DEV")"
[ "$(cat "/sys/block/$NAME/removable" 2>/dev/null)" = "1" ] || die "$NAME не съёмное устройство"
[ "$(cat "/sys/block/$NAME/ro" 2>/dev/null)" = "0" ] || die "$NAME защищена от записи"

BYTES="$(blockdev --getsize64 "$DEV")"
IMG_BYTES="$(stat -c %s "$IMG")"
[ "$BYTES" -ge "$IMG_BYTES" ] || die "образ ($IMG_BYTES) больше устройства ($BYTES)"

echo "Устройство: $DEV ($(lsblk -dno MODEL "$DEV" 2>/dev/null || true), $((BYTES/1024/1024/1024)) GiB)"
echo "Образ:      $IMG ($((IMG_BYTES/1024/1024)) MiB)"
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS "$DEV" || true
echo "ВНИМАНИЕ: все данные на $DEV будут уничтожены."
read -r -p "Для подтверждения введите путь устройства ($DEV): " confirm
[ "$confirm" = "$DEV" ] || die "отменено"

for part in $(lsblk -nro NAME "$DEV" | tail -n +2); do
	umount -f "/dev/$part" 2>/dev/null || true
done
swapoff -a 2>/dev/null || true

echo "==> Стираю подписи/начало/хвост"
wipefs -a "$DEV" >/dev/null 2>&1 || true
dd if=/dev/zero of="$DEV" bs=1M count=32 oflag=direct status=none
dd if=/dev/zero of="$DEV" bs=1M count=16 seek=$((BYTES/1048576 - 16)) oflag=direct status=none
sync
blockdev --rereadpt "$DEV" 2>/dev/null || true

echo "==> Пишу образ"
dd if="$IMG" of="$DEV" bs=8M conv=fsync status=progress
sync

echo "==> Проверяю (md5 всего образа с носителя)"
SRC="$(md5sum "$IMG" | cut -d' ' -f1)"
DST="$(dd if="$DEV" bs=8M iflag=count_bytes count="$IMG_BYTES" status=none | md5sum | cut -d' ' -f1)"
echo "образ: $SRC"
echo "карта: $DST"
[ "$SRC" = "$DST" ] || die "несовпадение md5 — запись повреждена"
echo "OK: запись совпала"

sync
udisksctl power-off -b "$DEV" 2>/dev/null || true
echo "Готово, карту можно вынимать."
