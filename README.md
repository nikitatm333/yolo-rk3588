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
│   ├── calib_cam/           # исходные кадры с камеры (gitignore)
│   ├── coco/                # скачанные COCO-датасеты (gitignore)
│   ├── images/              # подготовленные картинки (gitignore)
│   ├── val_cam/             # holdout для проверки (gitignore)
│   └── coco_80_labels_list.txt  (скачивается, gitignore)
├── models/                  # yolo11n.onnx и *.rknn (gitignore)
├── vendor/                  # скачанный toolkit/runtime (gitignore)
├── out/                     # временные файлы конвертации/логи UART (gitignore)
├── board/                   # демо-приложение для платы
│   ├── yolo_live.cpp        # камера -> NPU -> HDMI (YOLO11 postprocess)
│   └── build.sh             # кросс-сборка под sysroot Buildroot
└── tools/
    ├── deploy_model.sh      # положить .rknn в BSP-оверлей (+ пересборка образа)
    ├── flash_sd.sh          # безопасная запись SD-образа
    ├── collect_uart.sh      # захват UART-лога платы в файл
    ├── prepare_calib.sh     # 640x640 letterbox + datasets/calib.txt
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

## Видеодетекция с камеры (HDMI)

Сборка демо на PC (кросс-компилятор из Buildroot sysroot):

```bash
./board/build.sh
install -m 0755 out/yolo_live \
  /home/work/rockchip/macrogroup/bsp/buildroot/board/diasom/overlay/root/yolo_live
install -m 0644 datasets/coco_80_labels_list.txt \
  /home/work/rockchip/macrogroup/bsp/buildroot/board/diasom/overlay/root/
```

Запуск на плате (по умолчанию `/root/yolo11n_i8.rknn`, `/dev/video5`, 1280x720, HDMI):

```bash
/root/yolo_live                                  # камера -> NPU -> HDMI
/root/yolo_live --size 640x480                   # меньше трафика на кадр
/root/yolo_live --image /root/bus.jpg            # проверка на картинке
/root/yolo_live --no-display                     # без вывода на дисплей
/root/yolo_live --model /root/yolo11n_fp.rknn --conf 0.3 --nms 0.5
/root/yolo_live --mask 0_1_2 --camera /dev/video5
```

Опции: `--model`, `--labels`, `--camera`, `--size WxH`, `--stream-size WxH`, `--fps`, `--conf`,
`--nms`, `--mask auto|0|1|2|0_1|0_1_2`, `--no-display`, `--image`, `--save`.
Порог уверенности по умолчанию — `0.40` (убирает слабые ложные срабатывания
вроде 0.3 на мыши/клавиатуре; при необходимости можно снизить `--conf 0.25`).

### IMX327 (MIPI CSI1) через ISP: `mipi_isp` → YOLO11 → HDMI

`/usr/bin/mipi_isp` снимает IMX327 через rkcif → rkisp readback и отдаёт NV12-кадры
1920×1080 в stdout (`-o -`). `yolo_live` умеет читать такой поток через
`--camera -` (или из файла `.nv12`), поэтому связка запускается одной командой:

```bash
# обёртка в образе: mipi_isp -o - | yolo_live --camera - --stream-size 1920x1080
/usr/bin/mipi_yolo

# или вручную
/usr/bin/mipi_isp -o - | /root/yolo_live --camera - --stream-size 1920x1080
```

По умолчанию кадр камеры 1920×1080 (NV12) рисуется 1:1 в левом верхнем углу
HDMI-экрана 2560×1440 на чёрном фоне (16:9 без искажений/масштабирования).
Инференс идёт в 2 параллельных RKNN-контекста (ядра NPU 0 и 1). Доп. аргументы
передаются в `yolo_live`:

```bash
/usr/bin/mipi_yolo --fullscreen                  # 1920x1080 -> 2560x1440 (16:9, без искажений)
/usr/bin/mipi_yolo --size 1280x720               # обрабатывать/показать 1280x720
/usr/bin/mipi_yolo --conf 0.3 --view 0,0,1920,1080
/usr/bin/mipi_yolo --workers 3                   # 3 RKNN-контекста (NPU 0,1,2)
/usr/bin/mipi_yolo --no-display                  # только лог FPS/объектов
MIPI_ISP_ARGS="-e 350" /usr/bin/mipi_yolo        # фиксированная экспозиция
MIPI_ISP_ARGS="-v" /usr/bin/mipi_yolo            # подробный лог mipi_isp
YOLO_PROFILE=1 /usr/bin/mipi_yolo --no-display   # профилировка этапов
```

Проверка без камеры (NV12-файл, 1920×1080):

```bash
/root/yolo_live --camera /tmp/frames.nv12 --stream-size 1920x1080 --no-display
```

Фильтр классов (без переконвертации модели, COCO id или имена):

```bash
/usr/bin/mipi_yolo --classes 0,2,5,7        # person, car, bus, truck
/usr/bin/mipi_yolo --classes person,car
/root/yolo_live --image /root/bus.jpg --classes person
```

### Снимки чистого потока без детекции: `/usr/bin/mipi_capture`

Отдельная программа для калибровочных кадров: сама запускает `mipi_isp -o -`,
декодирует NV12 1920×1080 в BGR и сохраняет **чистые JPG без рамок/HUD** по
клавише или `SIGUSR1`. Опционально показывает чистый preview на HDMI.

```bash
# в фоне (UART/SSH остаётся свободен)
mkdir -p /run/calib_cam
/usr/bin/mipi_capture --outdir /run/calib_cam --no-display &
# снимок по команде:
kill -USR1 $(pidof mipi_capture)

# в интерактивном терминале (UART/SSH -t): 's'/пробел/Enter — снимок, 'q' — выход
/usr/bin/mipi_capture --outdir /run/calib_cam

# автоснимок каждого 60-го кадра + чистый preview на HDMI
/usr/bin/mipi_capture --outdir /run/calib_cam --every 60

# фиксированная экспозиция для части калибровочных кадров
MIPI_ISP_ARGS="-e 350" /usr/bin/mipi_capture --outdir /run/calib_cam
```

`/run` — tmpfs 3 ГБ, поэтому 100–150 JPG (~50 МБ) помещаются; после съёмки
скопировать на хост (`scp -r root@10.0.0.1:/run/calib_cam ...`) до перезагрузки.

## Скрипты

### `download_packages.sh`
Скачивает в `vendor/` и `models/`: `yolo11n.onnx` + `bus.jpg` + список классов COCO,
wheel `rknn-toolkit2 2.3.2` (cp312 x86_64), `requirements_cp312-2.3.2.txt`,
`convert.py` из `rknn_model_zoo`, `librknnrt.so`/`rknn_api.h` (aarch64).
Если нет `datasets/calib.txt` — создаёт из картинок в `datasets/images/`.

### `convert.sh [onnx] [i8|fp] [out.rknn]`
Запускает `rknn_convert.py` в готовом docker-образе `rknn-toolkit2:2.3.2`
(образ собирается вручную: `docker build -t rknn-toolkit2:2.3.2 .`).
Готовит `out/calib-container.txt` (пути `/work/...` для контейнера), результат
конвертации возвращает владельцу-пользователю.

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

Для нормальной int8-калибровки положите n разных картинок в
`datasets/images/` и допишите их в `datasets/calib.txt`.

Удобная подготовка смешанного набора (кадры камеры + COCO):

```bash
# 1. скачать COCO128 в datasets/coco/coco128.zip и распаковать
mkdir -p datasets/coco && cd datasets/coco
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
unzip -q coco128.zip -d coco128
cd ../..

# 2. подготовить 640x640 letterbox + calib.txt, каждый 6-й кадр -> val_cam
HOLDOUT_EVERY=6 ./tools/prepare_calib.sh \
    datasets/calib_cam datasets/coco/coco128/coco128/images/train2017

# 3. перекалибровать модель
./convert.sh models/yolo11n.onnx i8
```

`prepare_calib.sh` приводит все картинки к 640×640 letterbox (pad 114, как в
`yolo_live`), пишет `datasets/calib.txt` и при `HOLDOUT_EVERY=N` откладывает
каждую N-ю картинку в `datasets/val_cam/` для проверки.

## Версии (не смешивать)

- `rknn-toolkit2` = 2.3.2 (PC, Python 3.12)
- `librknnrt.so` = 2.3.2 (плата)
- `rknpu.ko` = 0.9.8 (плата)
