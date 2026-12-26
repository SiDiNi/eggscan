# 🥚 EggScan — детектирование яиц и пустых ячеек в упаковке

**Сайт:** <https://eggscan.vorune.shop> · **API (Swagger):** <https://eggscan.vorune.shop/api/docs> · **Документация API:** [docs/API.md](docs/API.md) · **Пояснительная записка:** [docs/report/Пояснительная_записка.md](docs/report/Пояснительная_записка.md)

EggScan — веб-сервис на базе **YOLO26n**, который по одной фотографии упаковки яиц находит **яйца** и **пустые ячейки**, рисует разметку на фото, считает занятые/пустые/всего ячеек и измеряет размеры каждого объекта в пикселях исходного изображения.

![EggScan](docs/screenshots/desktop.png)

## Возможности

- Загрузка фото: drag-and-drop, выбор файла, примеры; JPG, PNG, WebP, BMP, **HEIC/HEIF** (iPhone), до 20 МБ.
- Классы: `0 = egg` (яйцо / занятая ячейка), `1 = empty_cell` (пустая ячейка).
- Результат: размеченное изображение (янтарные рамки — яйца, бирюзовые — пустые ячейки), счётчики «Яйца / Пустые ячейки / Всего ячеек», заполненность, средние размеры, время инференса, список объектов с уверенностью и размерами, скачивание разметки.
- Настройка порога уверенности `conf` (0.05–0.95) с повторным анализом.
- REST API (FastAPI) + интерактивная OpenAPI-документация; модель исполняется через ONNX Runtime на CPU (без PyTorch в продакшене).
- Тёмный адаптивный интерфейс без внешних CDN; HTTPS с автопродлением сертификата Let's Encrypt.

## Качество модели

Обучение: `yolo26n.pt` → дообучение на 2 классах, 20 реальных фото (12 train / 4 val / 4 test) + 18 синтетических композитов только в train (итого 30 в train), 40 эпох (лучшая по val), imgsz 512, CPU.

| Выборка | Precision | Recall | mAP50 | mAP50-95 |
|---------|-----------|--------|-------|----------|
| val (4 фото) | 0.956 | 0.896 | 0.963 | 0.614 |
| **test (4 фото)** | **0.975** | **0.898** | **0.959** | **0.508** |

AP50 на тесте по классам: `egg` — 1.000, `empty_cell` — 0.917.  
Проверка размеров на тесте: MAE ширины 10.05 %, высоты 7.94 % (8.99 % по ширине и высоте вместе).  
Подробности: [docs/report/Пояснительная_записка.md](docs/report/Пояснительная_записка.md), [docs/training/](docs/training/), [models/metrics.json](models/metrics.json).

## Структура репозитория

```
backend/            FastAPI-приложение и ONNX-инференс (inference.py, main.py, requirements.txt)
frontend/           Статический SPA: index.html, styles.css, app.js, шрифты, примеры, favicon
ml/                 train.py, make_synth.py, export_metrics.py, size_check.py
dataset/            data.yaml, метки и изображения train/val/test (YOLO-формат), annotation_summary.json
dataset_synth/      Датасет с синтетическими композитами в train (используется для обучения)
models/             best.onnx, best.pt, metrics.json
docs/               API.md, report/ (записка, презентация, сценарии видео), training/ (графики, отчёты)
deploy/             upload.py, eggscan.service, nginx-eggscan.conf
tests/              Интеграционные тесты API (pytest)
```

## Быстрый старт (локально)

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8100
# открыть http://127.0.0.1:8100  (Swagger: http://127.0.0.1:8100/api/docs)
```

Пример запроса:

```bash
curl -X POST http://127.0.0.1:8100/api/analyze -F "file=@frontend/examples/img_8016.jpg" -F "conf=0.25"
```

## Обучение и экспорт модели

```bash
pip install -r requirements-dev.txt
python ml/make_synth.py                                            # синтетические композиты (только train)
python ml/train.py --data dataset_synth/data.yaml --name final --epochs 90 --imgsz 512 --batch 12
python ml/export_metrics.py --run runs/final                       # ONNX + models/metrics.json + графики
python ml/size_check.py                                            # проверка размеров на test
```

> Исходные HEIC-фото и изображения датасета в репозиторий не входят (они у автора работы); в репозитории лежат YOLO-метки (`dataset/labels/`), `data.yaml` и скрипты конвертации/разметки/обучения. Полный архив с изображениями — `docs/report/eggscan_source.zip` (в комплекте поставки).

## Тесты

```bash
# против запущенного сервера
set EGGSCAN_API=https://eggscan.vorune.shop
python -m pytest tests -q
```

## Деплой

```bash
python deploy/upload.py          # tar.gz → SFTP → /opt/eggscan (RHOST/RUSER/RPASS в окружении)
# на сервере:
cp /opt/eggscan/deploy/eggscan.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now eggscan
cp /opt/eggscan/deploy/nginx-eggscan.conf /etc/nginx/sites-available/eggscan && ln -sf /etc/nginx/sites-available/eggscan /etc/nginx/sites-enabled/
nginx -t && systemctl reload nginx
certbot --nginx -d eggscan.vorune.shop
```

Прод-стек: Ubuntu · nginx · uvicorn (1 воркер, 127.0.0.1:8100) · systemd · ONNX Runtime CPU · certbot.

## Ограничения

- Модель обучена на 20 реальных фото одного типа лотка 2×5 (на деревянном столе); в реальных кадрах не более одного яйца, сцены с несколькими яйцами представлены только синтетикой.
- Сильные наклонные ракурсы, перекрытия и крупные планы распознаются хуже.
- Инференс на CPU занимает ~0,2–1,0 с на фото.

## Лицензия

Учебный проект. Исходные фотографии — собственность автора работы.
