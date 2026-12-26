# EggScan API — документация

Базовый URL: `https://eggscan.vorune.shop`

Интерактивная документация (Swagger UI): <https://eggscan.vorune.shop/api/docs>  
OpenAPI-схема: <https://eggscan.vorune.shop/api/openapi.json>  
ReDoc: <https://eggscan.vorune.shop/api/redoc>

Все ответы — JSON в кодировке UTF-8. Ошибки возвращаются в едином формате:

```json
{ "success": false, "error": "Текст ошибки" }
```

| Код | Значение |
|-----|----------|
| 200 | Успех |
| 400 | Файл не передан или пустой |
| 413 | Файл больше 20 МБ |
| 415 | Неподдерживаемый формат файла |
| 422 | Не удалось открыть / декодировать изображение |
| 500 | Внутренняя ошибка обработки |

---

## GET /api/health

Проверка состояния сервиса и загруженной модели.

**Ответ 200**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model": "YOLO26n",
  "version": "1.0.0",
  "uptime_sec": 1234.5
}
```

---

## GET /api/model

Карточка модели: классы, формат, входной размер и метрики на валидационной и тестовой выборках.

**Ответ 200**

```json
{
  "model_name": "YOLO26n",
  "weights": "best.onnx",
  "format": "ONNX Runtime (CPU)",
  "classes": [
    { "id": 0, "name": "egg", "label": "Яйцо" },
    { "id": 1, "name": "empty_cell", "label": "Пустая ячейка" }
  ],
  "task": "object detection",
  "input_size": 512,
  "metrics": {
    "model_name": "YOLO26n",
    "test": {
      "images": 4,
      "instances": 40,
      "precision": 0.0,
      "recall": 0.0,
      "map50": 0.0,
      "map50_95": 0.0,
      "per_class": {
        "egg": { "map50": 0.0 },
        "empty_cell": { "map50": 0.0 }
      }
    },
    "val": { "...": "тот же формат" },
    "dataset": { "real_photos": 20, "train": 12, "val": 4, "test": 4, "synthetic_train": 12 }
  }
}
```

> Фактические числовые метрики см. в ответе `GET /api/model` и в файле [`models/metrics.json`](../models/metrics.json).

---

## GET /api/examples

Список демонстрационных фотографий, доступных на сайте (`frontend/examples/*`).

**Ответ 200**

```json
{
  "examples": [
    { "file": "img_8016.jpg", "title": "Упаковка + 1 яйцо", "desc": "Вид сверху, 10 ячеек: 1 яйцо и 9 пустых" }
  ]
}
```

---

## POST /api/analyze

Основной метод: анализ фотографии упаковки яиц.

**Тело запроса** — `multipart/form-data`:

| Поле | Тип | Обязательно | По умолчанию | Описание |
|------|-----|-------------|--------------|----------|
| `file` | файл | да | — | Изображение: JPG, JPEG, PNG, WebP, BMP, HEIC/HEIF. До 20 МБ. |
| `conf` | float | нет | 0.25 | Порог уверенности детекции, приводится к диапазону 0.05–0.95 |
| `iou` | float | нет | 0.45 | Порог IoU для NMS, приводится к диапазону 0.10–0.90 |

**Пример запроса (cURL)**

```bash
curl -X POST https://eggscan.vorune.shop/api/analyze \
  -F "file=@eggs.jpg" \
  -F "conf=0.25" \
  -F "iou=0.45"
```

**Пример (JavaScript)**

```javascript
const form = new FormData();
form.append("file", fileInput.files[0]);
form.append("conf", "0.25");

const res = await fetch("https://eggscan.vorune.shop/api/analyze", {
  method: "POST",
  body: form,
});
const data = await res.json();
console.log(data.counts);
```

**Ответ 200**

| Поле | Тип | Описание |
|------|-----|----------|
| `success` | bool | `true` при успешном анализе |
| `filename` | string | Имя загруженного файла |
| `image.width`, `image.height` | int | Размер исходного изображения в пикселях (с учётом EXIF-поворота) |
| `counts.eggs` | int | Найдено яиц |
| `counts.occupied_cells` | int | Занятых ячеек (равно числу яиц — каждое яйцо находится в ячейке) |
| `counts.empty_cells` | int | Найдено пустых ячеек |
| `counts.total_cells` | int | Всего ячеек в кадре = `eggs + empty_cells` |
| `counts.occupancy_percent` | float | Заполненность, % = `eggs / total_cells * 100` |
| `detections[]` | array | Список найденных объектов (см. ниже) |
| `detections[].class_id` | int | `0` — яйцо, `1` — пустая ячейка |
| `detections[].class_name` | string | `egg` / `empty_cell` |
| `detections[].label` | string | Русская подпись: `Яйцо` / `Пустая ячейка` |
| `detections[].confidence` | float | Уверенность модели, 0…1 |
| `detections[].bbox` | [x1,y1,x2,y2] | Координаты рамки в пикселях исходного изображения |
| `detections[].bbox_norm` | [x1,y1,x2,y2] | Те же координаты, нормированные в 0…1 |
| `detections[].width_px`, `height_px` | float | Размеры объекта в пикселях исходного изображения |
| `measurements.egg_mean_width_px`, `egg_mean_height_px` | float \| null | Средние размеры найденных яиц, px |
| `measurements.empty_cell_mean_width_px`, `empty_cell_mean_height_px` | float \| null | Средние размеры пустых ячеек, px |
| `annotated_image` | string | Размеченное изображение JPEG в виде data-URL `data:image/jpeg;base64,...` |
| `inference_ms` | float | Полное время обработки запроса на сервере, мс |
| `params` | object | Применённые параметры `conf`, `iou`, `imgsz` |
| `model` | object | Название и версия модели |

**Пример ответа (сокращён)**

```json
{
  "success": true,
  "filename": "IMG_8019.jpg",
  "image": { "width": 4284, "height": 5712, "format": "JPEG/PNG/WebP/HEIC" },
  "counts": {
    "eggs": 1,
    "occupied_cells": 1,
    "empty_cells": 9,
    "total_cells": 10,
    "occupancy_percent": 10.0
  },
  "detections": [
    {
      "class_id": 0,
      "class_name": "egg",
      "label": "Яйцо",
      "confidence": 0.9312,
      "bbox": [1703.4, 1398.2, 2237.1, 2027.4],
      "bbox_norm": [0.39761, 0.24478, 0.52219, 0.35494],
      "width_px": 533.7,
      "height_px": 629.2
    },
    {
      "class_id": 1,
      "class_name": "empty_cell",
      "label": "Пустая ячейка",
      "confidence": 0.884,
      "bbox": [2210.0, 1490.5, 2701.2, 2031.8],
      "bbox_norm": [0.51587, 0.26094, 0.63053, 0.35571],
      "width_px": 491.2,
      "height_px": 541.3
    }
  ],
  "measurements": {
    "egg_mean_width_px": 533.7,
    "egg_mean_height_px": 629.2,
    "empty_cell_mean_width_px": 480.1,
    "empty_cell_mean_height_px": 520.5
  },
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "inference_ms": 812.6,
  "params": { "conf": 0.25, "iou": 0.45, "imgsz": 512 },
  "model": { "name": "YOLO26n", "version": "eggscan-yolo26n-v1" }
}
```

**Пример ошибки (422)**

```json
{ "success": false, "error": "Не удалось открыть изображение: cannot identify image file" }
```

### Особенности реализации

- **EXIF**: поворот камеры применяется автоматически (`ImageOps.exif_transpose`).
- **HEIC/HEIF**: поддерживается через `pillow-heif` (фото iPhone загружаются как есть).
- **Большие изображения**: если большая сторона > 1800 px, для инференса используется уменьшенная копия, а координаты пересчитываются обратно в систему исходного изображения.
- **Препроцессинг**: letterbox до 512×512 (серый фон 114), BGR→RGB, масштаб 1/255; нормализация встроена в ONNX-модель.
- **Постпроцессинг**: выход модели `(1, 6, 5376)` — `xywh` + 2 класса; порог `conf`, NMS с порогом `iou`, клиппинг рамок по границам фото.
- **Приватность**: загруженные файлы не сохраняются на диск, обрабатываются в памяти.
- **CORS**: разрешены запросы с любых источников (`*`) для методов GET/POST/OPTIONS.

---

## Проверка вручную

```bash
curl https://eggscan.vorune.shop/api/health
curl https://eggscan.vorune.shop/api/model
curl -X POST https://eggscan.vorune.shop/api/analyze -F "file=@images/IMG_8019.jpg" -o result.json
```
