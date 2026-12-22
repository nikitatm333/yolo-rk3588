# yolo-rk3588

Конвертация YOLO11 (Ultralytics ONNX) в `.rknn` для NPU RK3588
(вендорский стек: `rknn-toolkit2 2.3.2` + `librknnrt 2.3.2` + `rknpu 0.9.8`)
и сопутствующие инструменты.

## Структура

```
.
├── README.md
├── .gitignore / .dockerignore
├── Dockerfile               # python:3.12-slim + rknn-toolkit2 2.3.2
├── download_packages.sh     # скачать модель, тестовые данные, toolkit, runtime
├── convert.sh               # ONNX -> RKNN в docker
├── datasets/
│   ├── calib.txt            # список картинок для int8-калибровки (в git)
│   ├── images/              # сами картинки (gitignore)
│   └── coco_80_labels_list.txt  (скачивается, gitignore)
├── models/                  # yolo11n.onnx и *.rknn (gitignore)
├── vendor/                  # скачанный toolkit/runtime (gitignore)
├── out/                     # временные файлы конвертации/логи UART (gitignore)
├── board/                   # исходники демо под плату (позже)
└── tools/
    ├── deploy_model.sh      # положить .rknn в BSP-оверлей (+ пересборка образа)
    ├── flash_sd.sh          # безопасная запись SD-образа
    ├── collect_uart.sh      # захват UART-лога платы в файл
    └── check_board.sh       # диагностика платы (запускать на плате)
```

## Быстрый старт

```bash
# 1. Скачать всё необходимое (идемпотентно)
./download_packages.sh

# 2. Конвертировать yolo11n.onnx -> models/yolo11n_i8.rknn
./convert.sh

#    или fp16:
./convert.sh models/yolo11n.onnx fp

# 3. Доставить модель в BSP и пересобрать образ
tools/deploy_model.sh models/yolo11n_i8.rknn --rebuild

# 4. Записать образ на карту
sudo tools/flash_sd.sh \
  /home/work/rockchip/macrogroup/bsp/output/ds-rk35xx-evb/images/ds-rk3588-btb-evb-sdcard.img \
  /dev/sdX

# 5. На плате:
/root/rknn_smoke /root/yolo11n_i8.rknn 100 0_1_2
```

## Скрипты

### `download_packages.sh`
Скачивает в `vendor/` и `models/`: `yolo11n.onnx` + `bus.jpg` + список классов COCO,
wheel `rknn-toolkit2 2.3.2` (cp312 x86_64), `requirements_cp312-2.3.2.txt`,
`convert.py` из `rknn_model_zoo`, `librknnrt.so`/`rknn_api.h` (aarch64).
Если нет `datasets/calib.txt` — создаёт из картинок в `datasets/images/`.

### `convert.sh [onnx] [i8|fp] [out.rknn]`
Собирает (один раз) docker-образ `rknn-toolkit2:2.3.2` из `Dockerfile`.
Готовит `out/calib-container.txt` (пути `/work/...` для контейнера) и
`out/convert_run.py` (копия `convert.py` с подменённым `DATASET_PATH`).
Запускает `docker run` с репо, смонтированным в `/work`, результат — `.rknn`.

По умолчанию: `models/yolo11n.onnx` → `models/yolo11n_i8.rknn`.

### `tools/deploy_model.sh <model.rknn> [--rebuild]`
Копирует `.rknn` в `board/diasom/overlay/root/` BSP
(путь можно переопределить `BSP_ROOT`, `OUTPUT_DIR`, `OVERLAY_ROOT`).
С `--rebuild` делает `make -C output/ds-rk35xx-evb` (rootfs + SD-образ).

### `tools/flash_sd.sh <image.img> /dev/sdX`
Запускать через `sudo`. Проверяет, что устройство съёмное и подходит по размеру,
спрашивает подтверждение, снимает маунты, стирает старые подписи/начало/хвост,
пишет образ с `conv=fsync`, сверяет md5 всего записанного объёма, делает eject.

### `tools/collect_uart.sh [port] [seconds] [outfile]`
Захват лога UART (по умолчанию `/dev/ttyUSB0`, 1500000 8N1, 120 с) в файл
`out/uart-YYYYmmdd-HHMMSS.log`.

### `tools/check_board.sh`
Запускать **на плате** (`sh check_board.sh`): выводит данные о системе,
NPU/`rknpu`, `/dev/dri`, USB-камере (`/dev/video*`), дисплее/DRM, weston, сети.

## Калибровка для int8

`datasets/calib.txt` — пути относительно корня репо, по одному на строку:

```
datasets/images/bus.jpg
```

Для нормальной int8-калибровки положите 10–20 разных картинок в
`datasets/images/` и допишите их в `datasets/calib.txt`.

## Версии (не смешивать)

- `rknn-toolkit2` = 2.3.2 (PC, Python 3.12)
- `librknnrt.so` = 2.3.2 (плата)
- `rknpu.ko` = 0.9.8 (плата)
