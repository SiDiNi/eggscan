"""EggScan inference engine: YOLO26n (ONNX Runtime) + annotation renderer.

No PyTorch / Ultralytics dependency is required at serving time.
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # optional HEIC/HEIF support (iPhone photos)
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pillow_heif = None

import onnxruntime as ort

CLASS_NAMES = {0: "egg", 1: "empty_cell"}
CLASS_LABELS_RU = {0: "Яйцо", 1: "Пустая ячейка"}
# BGR colors for OpenCV drawing
COLORS = {0: (60, 180, 255), 1: (212, 226, 77)}  # egg: amber, empty: teal-green


def letterbox(img: np.ndarray, new_shape: int = 640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    dw, dh = (new_shape - nw) / 2, (new_shape - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class EggDetector:
    def __init__(self, model_path: str | Path, metrics_path: str | Path | None = None, imgsz: int = 640):
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.metrics: dict[str, Any] = {}
        if metrics_path and Path(metrics_path).exists():
            self.metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ infer
    def _run(self, blob: np.ndarray) -> list[np.ndarray]:
        return self.session.run(self.output_names, {self.input_name: blob})

    def detect(self, bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> list[dict[str, Any]]:
        h0, w0 = bgr.shape[:2]
        img, ratio, (pad_x, pad_y) = letterbox(bgr, self.imgsz)
        blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0
        blob = blob[None]
        outs = self._run(blob)
        pred = np.asarray(outs[0])
        dets: list[tuple[float, float, int, float, float, float, float]] = []

        # YOLO26 end-to-end output: (1, N, 6) -> x1, y1, x2, y2, score, class
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
        if pred.ndim == 2 and pred.shape[1] == 6 and pred.shape[0] <= 600:
            for row in pred:
                score = float(row[3])
                if score < conf:
                    continue
                cls = int(round(float(row[5])))
                if cls not in CLASS_NAMES:
                    continue
                x1, y1, x2, y2 = [float(v) for v in row[:4]]
                # coordinates are in letterboxed pixel space
                x1, x2 = (x1 - pad_x) / ratio, (x2 - pad_x) / ratio
                y1, y2 = (y1 - pad_y) / ratio, (y2 - pad_y) / ratio
                dets.append((score, float(cls), x1, y1, x2, y2, 0.0))
        else:
            # classic YOLO output: (84, N) or (N, 6/84) -> transpose to (N, 4+nc)
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T
            boxes_xywh = pred[:, :4]
            cls_scores = pred[:, 4:]
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(pred)), cls_ids]
            mask = scores >= conf
            boxes_xywh, scores, cls_ids = boxes_xywh[mask], scores[mask], cls_ids[mask]
            if len(boxes_xywh):
                b = xywh2xyxy(boxes_xywh)
                keep = nms(b, scores, iou)
                for i in keep:
                    cls = int(cls_ids[i])
                    if cls not in CLASS_NAMES:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in b[i]]
                    x1, x2 = (x1 - pad_x) / ratio, (x2 - pad_x) / ratio
                    y1, y2 = (y1 - pad_y) / ratio, (y2 - pad_y) / ratio
                    dets.append((float(scores[i]), float(cls), x1, y1, x2, y2, 0.0))

        # clip to image + build result dicts with pixel measurements
        results = []
        for score, cls, x1, y1, x2, y2, _ in dets:
            x1, y1 = max(0.0, min(w0 - 1.0, x1)), max(0.0, min(h0 - 1.0, y1))
            x2, y2 = max(0.0, min(w0 - 1.0, x2)), max(0.0, min(h0 - 1.0, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            results.append({
                "class_id": int(cls),
                "class_name": CLASS_NAMES[int(cls)],
                "label": CLASS_LABELS_RU[int(cls)],
                "confidence": round(score, 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "bbox_norm": [round(x1 / w0, 5), round(y1 / h0, 5), round(x2 / w0, 5), round(y2 / h0, 5)],
                "width_px": round(x2 - x1, 2),
                "height_px": round(y2 - y1, 2),
            })
        results.sort(key=lambda d: (d["class_id"], -d["confidence"]))
        return results

    # ---------------------------------------------------------------- public
    def analyze_bytes(self, data: bytes, conf: float = 0.25, iou: float = 0.45, max_side: int = 1800) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            pil = Image.open(io.BytesIO(data))
            pil = ImageOps.exif_transpose(pil)
            if pil.mode not in ("RGB", "L"):
                pil = pil.convert("RGB")
            bgr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Не удалось открыть изображение: {exc}") from exc
        if min(bgr.shape[:2]) < 32:
            raise ValueError("Изображение слишком маленькое")
        h0, w0 = bgr.shape[:2]
        # downscale for inference speed if huge (keep original coordinate system)
        scale = 1.0
        if max(h0, w0) > max_side:
            scale = max_side / max(h0, w0)
            small = cv2.resize(bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        dets = self.detect(small, conf=conf, iou=iou)
        if scale != 1.0:
            for d in dets:
                b = d["bbox"]
                b2 = [v / scale for v in b]
                d["bbox"] = [round(v, 2) for v in b2]
                d["bbox_norm"] = [round(b2[0] / w0, 5), round(b2[1] / h0, 5), round(b2[2] / w0, 5), round(b2[3] / h0, 5)]
                d["width_px"] = round(b2[2] - b2[0], 2)
                d["height_px"] = round(b2[3] - b2[1], 2)
        eggs = [d for d in dets if d["class_name"] == "egg"]
        empty = [d for d in dets if d["class_name"] == "empty_cell"]
        total = len(eggs) + len(empty)
        elapsed = (time.perf_counter() - t0) * 1000
        annotated = self.annotate(bgr, dets)
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 86])
        annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        mean = lambda arr, key: round(float(np.mean([d[key] for d in arr])), 2) if arr else None
        return {
            "success": True,
            "image": {"width": int(w0), "height": int(h0), "format": "JPEG/PNG/WebP/HEIC"},
            "counts": {
                "eggs": len(eggs),
                "occupied_cells": len(eggs),
                "empty_cells": len(empty),
                "total_cells": total,
                "occupancy_percent": round(100.0 * len(eggs) / total, 1) if total else 0.0,
            },
            "detections": dets,
            "measurements": {
                "egg_mean_width_px": mean(eggs, "width_px"),
                "egg_mean_height_px": mean(eggs, "height_px"),
                "empty_cell_mean_width_px": mean(empty, "width_px"),
                "empty_cell_mean_height_px": mean(empty, "height_px"),
            },
            "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
            "inference_ms": round(elapsed, 1),
            "params": {"conf": conf, "iou": iou, "imgsz": self.imgsz},
            "model": {"name": self.metrics.get("model", "YOLO26n"), "version": "eggscan-yolo26n-v1"},
        }

    def annotate(self, bgr: np.ndarray, dets: list[dict[str, Any]], max_side: int = 1600) -> np.ndarray:
        h, w = bgr.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        img = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr.copy()
        thickness = max(2, int(round(max(img.shape[:2]) / 350)))
        font_scale = max(0.45, max(img.shape[:2]) / 1900)
        for d in dets:
            cls = d["class_id"]
            color = COLORS.get(cls, (255, 255, 255))
            x1, y1, x2, y2 = [int(round(v * scale)) for v in d["bbox"]]
            # soft fill + solid rounded-like rectangle
            overlay = img.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            img = cv2.addWeighted(overlay, 0.10, img, 0.90, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            if cls == 1:
                # inner dashed-style corner marks for empty cells
                L = max(8, int(min(x2 - x1, y2 - y1) * 0.16))
                for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                    cv2.line(img, (px, py), (px + dx * L, py), color, max(2, thickness - 1), cv2.LINE_AA)
                    cv2.line(img, (px, py), (px, py + dy * L), color, max(2, thickness - 1), cv2.LINE_AA)
            tag = f"{'EGG' if cls == 0 else 'EMPTY'} {d['confidence'] * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
            ty1 = max(0, y1 - th - 10)
            cv2.rectangle(img, (x1, ty1), (min(img.shape[1], x1 + tw + 12), ty1 + th + 10), color, -1, cv2.LINE_AA)
            cv2.putText(img, tag, (x1 + 6, ty1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 14, 20), max(1, thickness - 1), cv2.LINE_AA)
        # summary badge
        eggs = sum(1 for d in dets if d["class_id"] == 0)
        empty = sum(1 for d in dets if d["class_id"] == 1)
        text = f"EggScan  |  eggs: {eggs}  |  empty cells: {empty}  |  total cells: {eggs + empty}"
        fs = max(0.55, max(img.shape[:2]) / 1500)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(img, (0, 0), (min(img.shape[1], tw + 30), th + 26), (10, 14, 22), -1)
        cv2.putText(img, text, (15, th + 15), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 226, 130), 2, cv2.LINE_AA)
        return img
