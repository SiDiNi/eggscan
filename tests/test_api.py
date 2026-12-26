"""Integration tests for the EggScan API.

Run against a live server:
    set EGGSCAN_API=https://eggscan.vorune.shop
    python -m pytest tests -q
or locally:
    start uvicorn main:app --app-dir backend --port 8100
    set EGGSCAN_API=http://127.0.0.1:8100
"""
import io
import os
import sys
from pathlib import Path

import pytest
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("EGGSCAN_API", "http://127.0.0.1:8100").rstrip("/")
SAMPLE = ROOT / "frontend" / "examples" / "img_8016.jpg"


def _png_bytes(size=(640, 480), color=(180, 140, 90)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    r = requests.get(f"{API}/api/health", timeout=10)
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["model_loaded"] is True


def test_model_card():
    r = requests.get(f"{API}/api/model", timeout=10)
    assert r.status_code == 200
    j = r.json()
    assert j["model_name"] == "YOLO26n"
    assert {c["name"] for c in j["classes"]} == {"egg", "empty_cell"}
    assert j["metrics"]["test"]["map50"] > 0.5
    assert j["metrics"]["test"]["images"] == 4


def test_examples():
    r = requests.get(f"{API}/api/examples", timeout=10)
    assert r.status_code == 200
    ex = r.json()["examples"]
    assert len(ex) >= 3
    for e in ex:
        assert (ROOT / "frontend" / "examples" / e["file"]).exists()


def test_analyze_real_photo():
    with open(SAMPLE, "rb") as f:
        r = requests.post(f"{API}/api/analyze", files={"file": ("img_8016.jpg", f, "image/jpeg")}, data={"conf": "0.25"}, timeout=60)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["success"] is True
    c = j["counts"]
    assert c["eggs"] + c["empty_cells"] == c["total_cells"]
    assert c["occupied_cells"] == c["eggs"]
    assert len(j["detections"]) == c["total_cells"]
    assert j["annotated_image"].startswith("data:image/jpeg;base64,")
    assert j["inference_ms"] > 0
    for d in j["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        assert 0 <= x1 < x2 <= j["image"]["width"]
        assert 0 <= y1 < y2 <= j["image"]["height"]
        assert 0 <= d["confidence"] <= 1


def test_analyze_png_and_conf_filter():
    files = {"file": ("blank.png", _png_bytes(), "image/png")}
    hi = requests.post(f"{API}/api/analyze", files=files, data={"conf": "0.95"}, timeout=60).json()
    assert hi["success"] is True and hi["counts"]["total_cells"] == 0
    files = {"file": ("blank.png", _png_bytes(), "image/png")}
    lo = requests.post(f"{API}/api/analyze", files=files, data={"conf": "0.05"}, timeout=60).json()
    assert lo["success"] is True
    assert lo["params"]["conf"] == 0.05


def test_errors():
    assert requests.post(f"{API}/api/analyze", timeout=30).status_code == 422  # missing file
    empty = requests.post(f"{API}/api/analyze", files={"file": ("a.jpg", b"", "image/jpeg")}, timeout=30)
    assert empty.status_code == 400 and empty.json()["success"] is False
    bad = requests.post(f"{API}/api/analyze", files={"file": ("a.txt", b"hello", "text/plain")}, timeout=30)
    assert bad.status_code == 415
    junk = requests.post(f"{API}/api/analyze", files={"file": ("a.jpg", b"not an image", "image/jpeg")}, timeout=30)
    assert junk.status_code == 422
    big = requests.post(f"{API}/api/analyze", files={"file": ("big.jpg", b"0" * (21 * 1024 * 1024), "image/jpeg")}, timeout=60)
    assert big.status_code == 413


def test_frontend_served():
    r = requests.get(f"{API}/", timeout=10)
    assert r.status_code == 200
    assert "EggScan" in r.text
    for asset in ("styles.css", "app.js", "favicon.svg", "fonts/fonts.css"):
        assert requests.get(f"{API}/{asset}", timeout=10).status_code == 200, asset


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
