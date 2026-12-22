#!/bin/sh
# Диагностика платы DS-RK3588-BTB-EVB (запускать на самой плате под root).
# Быстро проверяет: NPU/RKNN, камеру, дисплей, сеть.
# Использование на плате: sh check_board.sh

echo "== система =="
uname -a
cat /proc/device-tree/compatible; echo
free -h
echo

echo "== NPU / RKNN =="
dmesg | grep -iE "rknpu|RKNPU" | tail -10
cat /sys/module/rknpu/version 2>/dev/null || echo "rknpu не загружен"
lsmod | grep -E "^rknpu" || true
ls -l /dev/dri/ 2>/dev/null
echo

echo "== камера (USB UVC) =="
ls -l /dev/video* 2>/dev/null
command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null
echo

echo "== дисплей =="
for s in /sys/class/drm/card*-*/status; do [ -f "$s" ] && echo "$s: $(cat "$s")"; done
ps | grep -E "weston" | grep -v grep || echo "weston не запущен"
echo

echo "== сеть =="
ip -br addr 2>/dev/null || ifconfig -a 2>/dev/null
