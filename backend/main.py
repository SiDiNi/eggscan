"""EggScan API server (FastAPI).

Endpoints:
  GET  /api/health           - service + model status
  GET  /api/model            - model card, classes, training/test metrics
  GET  /api/examples         - demo photos available on the site
  POST /api/analyze          - multipart upload: file + optional conf, iou
  GET  /api/docs             - Swagger UI, /api/openapi.json - OpenAPI schema
The frontend static site is served from the same app at / (in production nginx
serves it directly and proxies /api/ to this service).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from inference import CLASS_LABELS_RU, CLASS_NAMES, EggDetector

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("EGGSCAN_MODEL", str(ROOT / "models" / "best.onnx")))
METRICS_PATH = Path(os.getenv("EGGSCAN_METRICS", str(ROOT / "models" / "metrics.json")))
FRONTEND_DIR = Path(os.getenv("EGGSCAN_FRONTEND", str(ROOT / "frontend")))
MAX_UPLOAD_BYTES = int(os.getenv("EGGSCAN_MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
STARTED_AT = time.time()

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found: {MODEL_PATH}")
detector = EggDetector(MODEL_PATH, METRICS_PATH, imgsz=int(os.getenv("EGGSCAN_IMGSZ", "640")))

app = FastAPI(
    title="EggScan API",
    version="1.0.0",
    description=(
        "API детектора яиц и пустых ячеек в упаковке. Модель: YOLO26n (дообучена на 20 реальных фото). "
        "Метод POST /api/analyze принимает изображение и возвращает разметку, количество яиц, "
        "пустых и всего ячеек, а также размеры каждого объекта в пикселях исходного изображения."
    ),
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["service"], summary="Проверка состояния сервиса")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model": detector.metrics.get("model_name", "YOLO26n"),
        "version": app.version,
        "uptime_sec": round(time.time() - STARTED_AT, 1),
    }


@app.get("/api/model", tags=["service"], summary="Карточка модели и метрики")
def model_info():
    return {
        "model_name": detector.metrics.get("model_name", "YOLO26n"),
        "weights": detector.model_path.name,
        "format": "ONNX Runtime (CPU)",
        "classes": [{"id": k, "name": v, "label": CLASS_LABELS_RU[k]} for k, v in CLASS_NAMES.items()],
        "task": "object detection",
        "input_size": detector.imgsz,
        "metrics": detector.metrics,
    }


@app.get("/api/examples", tags=["service"], summary="Демонстрационные фотографии")
def examples():
    items = []
    ex_dir = FRONTEND_DIR / "examples"
    meta_path = ex_dir / "examples.json"
    if meta_path.exists():
        try:
            items = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            items = []
    return {"examples": items}


@app.post("/api/analyze", tags=["analysis"], summary="Анализ фотографии упаковки яиц")
async def analyze(
    file: UploadFile = File(..., description="Фото упаковки: JPG, PNG, WebP, BMP, HEIC/HEIF (до 20 МБ)"),
    conf: float = Form(0.25, description="Порог уверенности детекций (0.05–0.95)"),
    iou: float = Form(0.45, description="Порог IoU для NMS (0.1–0.9)"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл не передан")
    ext = Path(file.filename).suffix.lower()
    if ext and ext not in ALLOWED_EXT:
        raise HTTPException(status_code=415, detail=f"Неподдерживаемый формат файла: {ext}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Пустой файл")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Файл больше {MAX_UPLOAD_BYTES // (1024 * 1024)} МБ")
    conf = max(0.05, min(0.95, float(conf)))
    iou = max(0.1, min(0.9, float(iou)))
    try:
        result = detector.analyze_bytes(data, conf=conf, iou=iou)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Ошибка обработки изображения: {exc}") from exc
    result["filename"] = file.filename
    return JSONResponse(result)


@app.exception_handler(HTTPException)
async def http_exc_handler(request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "error": exc.detail})


# ---- static frontend (dev / single-process mode) -------------------------
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
