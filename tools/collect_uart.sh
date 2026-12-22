#!/usr/bin/env bash
# Захват лога UART-консоли платы (встроенный FT232, 1500000 8N1) в файл.
#
# Использование:
#   tools/collect_uart.sh [port] [seconds] [outfile]
# По умолчанию: /dev/ttyUSB0, 120 секунд, out/uart-YYYYmmdd-HHMMSS.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-/dev/ttyUSB0}"
SECS="${2:-120}"
OUT="${3:-$ROOT/out/uart-$(date +%Y%m%d-%H%M%S).log}"

[ -c "$PORT" ] || { echo "Нет порта $PORT" >&2; exit 1; }
command -v stty >/dev/null || { echo "Нет stty" >&2; exit 1; }

mkdir -p "$(dirname "$OUT")"
stty -F "$PORT" 1500000 raw -echo -crtscts
echo "Захват $PORT @1500000 -> $OUT (${SECS}с)"
timeout "$SECS" cat "$PORT" > "$OUT" || true
echo "Сохранено: $OUT ($(stat -c %s "$OUT") байт)"
