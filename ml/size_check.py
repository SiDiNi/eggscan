"""Compare predicted box sizes with manual ground truth on the test split.

Outputs docs/training/size_check.json with per-class MAE of width/height in px and %.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from inference import EggDetector  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    det = EggDetector(ROOT / 'models' / 'best.onnx', ROOT / 'models' / 'metrics.json', imgsz=512)
    img_dir = ROOT / 'dataset' / 'images' / 'test'
    lbl_dir = ROOT / 'dataset' / 'labels' / 'test'
    per_image = {}
    rel_w, rel_h, matched = [], [], 0
    total_gt = 0
    for p in sorted(img_dir.glob('*.jpg')):
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        res = det.analyze_bytes(p.read_bytes(), conf=0.25)
        preds = res['detections']
        gts = []
        for line in (lbl_dir / (p.stem + '.txt')).read_text().splitlines():
            c, cx, cy, w, h = line.split()
            c = int(c); cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            gts.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        total_gt += len(gts)
        used = set()
        img_rel_w, img_rel_h = [], []
        missed, false_pos = [], []
        for (c, x1, y1, x2, y2) in gts:
            best, bi = 0.0, -1
            for i, d in enumerate(preds):
                if i in used or d['class_id'] != c:
                    continue
                v = iou((x1, y1, x2, y2), d['bbox'])
                if v > best:
                    best, bi = v, i
            if bi >= 0 and best >= 0.5:
                used.add(bi)
                d = preds[bi]
                gw, gh = x2 - x1, y2 - y1
                rw, rh = abs(d['width_px'] - gw) / gw * 100, abs(d['height_px'] - gh) / gh * 100
                rel_w.append(rw); rel_h.append(rh); matched += 1
                img_rel_w.append(rw); img_rel_h.append(rh)
            else:
                missed.append((c, round(best, 2)))
        for i, d in enumerate(preds):
            if i not in used:
                false_pos.append((d['class_id'], round(d['confidence'], 2)))
        per_image[p.stem] = {
            'expected': {'eggs': sum(1 for g in gts if g[0] == 0), 'empty_cells': sum(1 for g in gts if g[0] == 1), 'total': len(gts)},
            'predicted': {'eggs': res['counts']['eggs'], 'empty_cells': res['counts']['empty_cells'], 'total': res['counts']['total_cells']},
            'matched': len(img_rel_w), 'missed': missed, 'false_pos': false_pos,
            'mae_w_pct': round(float(np.mean(img_rel_w)), 2) if img_rel_w else None,
            'mae_h_pct': round(float(np.mean(img_rel_h)), 2) if img_rel_h else None,
            'predicted_mean_size': None,
        }
    out = {
        'test_images': len(per_image), 'gt_objects': total_gt, 'matched': matched,
        'mean_abs_error_width_pct': round(float(np.mean(rel_w)), 2), 'mean_abs_error_height_pct': round(float(np.mean(rel_h)), 2),
        'mean_abs_error_pct': round(float(np.mean(rel_w + rel_h)), 2),
        'precision_at_iou50': round(matched / max(1, sum(v['predicted']['total'] for v in per_image.values())), 4),
        'recall_at_iou50': round(matched / max(1, total_gt), 4),
        'per_image': per_image,
    }
    dst = ROOT / 'docs' / 'training' / 'size_check.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
