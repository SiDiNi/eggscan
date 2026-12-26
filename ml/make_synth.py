"""Create synthetic multi-egg training photos by pasting real egg crops from
training photos into empty cells of other training photos.

Only the training split is augmented; val/test stay pure real photos.
"""
import os, shutil, random, cv2, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / 'dataset'
OUT = ROOT / 'dataset_synth'
random.seed(42); np.random.seed(42)

def load_labels(p):
    rows = []
    for line in open(p).read().strip().splitlines():
        c, cx, cy, w, h = line.split(); rows.append([int(c), float(cx), float(cy), float(w), float(h)])
    return rows

def save_labels(p, rows):
    with open(p, 'w') as f:
        for c, cx, cy, w, h in rows:
            f.write(f'{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n')

# clean output
if OUT.exists(): shutil.rmtree(OUT)
for sp in ['train', 'val', 'test']:
    (OUT / 'images' / sp).mkdir(parents=True)
    (OUT / 'labels' / sp).mkdir(parents=True)
    for f in (DS / 'images' / sp).glob('*.jpg'):
        shutil.copy2(f, OUT / 'images' / sp / f.name)
    for f in (DS / 'labels' / sp).glob('*.txt'):
        shutil.copy2(f, OUT / 'labels' / sp / f.name)

# collect egg crops from train photos
train_names = sorted(p.stem for p in (DS / 'images' / 'train').glob('*.jpg'))
egg_crops = []
for name in train_names:
    img = cv2.imread(str(DS / 'images' / 'train' / f'{name}.jpg'))
    H, W = img.shape[:2]
    if name not in ('IMG_8016', 'IMG_8017', 'IMG_8018'):
        continue
    for c, cx, cy, w, h in load_labels(DS / 'labels' / 'train' / f'{name}.txt'):
        if c != 0: continue
        x1, y1, x2, y2 = int((cx - w/2) * W), int((cy - h/2) * H), int((cx + w/2) * W), int((cy + h/2) * H)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        crop = img[y1:y2, x1:x2]
        # egg-shaped soft mask: ellipse covering most of the crop
        ch, cw = crop.shape[:2]
        mask = np.zeros((ch, cw), np.float32)
        cv2.ellipse(mask, (cw // 2, ch // 2), (int(cw * 0.49), int(ch * 0.49)), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(2, cw * 0.025))
        egg_crops.append((crop, mask, name))
print('egg crops:', len(egg_crops))

def make_egg(crop, mask, target_w, target_h, recolor, rng):
    ch, cw = crop.shape[:2]
    scale = min(target_w / cw, target_h / ch)
    nw, nh = max(8, int(cw * scale)), max(8, int(ch * scale))
    c2 = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m2 = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    # photometric jitter
    c2 *= rng.uniform(0.90, 1.08)
    if recolor:
        hsv = cv2.cvtColor(np.clip(c2, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.18, 0.38)       # white / cream egg
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(1.08, 1.22), 0, 250)
        c2 = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    else:
        hsv = cv2.cvtColor(np.clip(c2, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.85, 1.15)
        c2 = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    return np.clip(c2, 0, 255), m2

def paste(img, crop, mask, cx, cy, rng):
    H, W = img.shape[:2]
    h, w = crop.shape[:2]
    px = int(round(cx - w / 2)); py = int(round(cy - h / 2))
    # shadow under the egg (only a local patch is blurred for speed)
    pad = max(8, w // 2)
    sx1, sy1 = max(0, px - pad), max(0, py - pad)
    sx2, sy2 = min(W, px + w + pad), min(H, py + h + pad)
    if sx2 <= sx1 or sy2 <= sy1: return None
    sh = np.zeros((sy2 - sy1, sx2 - sx1), np.float32)
    cv2.ellipse(sh, (int(cx - sx1 + w * 0.05), int(cy - sy1 + h * 0.07)), (int(w * 0.48), int(h * 0.46)), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), max(3, w * 0.06))
    img[sy1:sy2, sx1:sx2] = (img[sy1:sy2, sx1:sx2].astype(np.float32) * (1 - 0.32 * sh[..., None])).astype(np.uint8)
    x1, y1 = max(0, px), max(0, py); x2, y2 = min(W, px + w), min(H, py + h)
    if x2 <= x1 or y2 <= y1: return None
    sub = img[y1:y2, x1:x2].astype(np.float32)
    csub = crop[y1 - py:y2 - py, x1 - px:x2 - px]
    msub = mask[y1 - py:y2 - py, x1 - px:x2 - px][..., None]
    img[y1:y2, x1:x2] = np.clip(sub * (1 - msub) + csub * msub, 0, 255).astype(np.uint8)
    return x1, y1, x2, y2

n_synth = 0
for name in train_names:
    if name in ('IMG_8020', 'IMG_8023', 'IMG_8024'):
        continue  # close-ups: pasted eggs would not match perspective
    img0 = cv2.imread(str(DS / 'images' / 'train' / f'{name}.jpg'))
    H, W = img0.shape[:2]
    rows0 = load_labels(DS / 'labels' / 'train' / f'{name}.txt')
    cell_idx = [i for i, r in enumerate(rows0) if r[0] == 1]
    n_egg0 = sum(1 for r in rows0 if r[0] == 0)
    for rep in range(2):
        rng = np.random.default_rng(1000 + n_synth)
        img = img0.copy()
        rows = [r[:] for r in rows0]
        if rep == 0:
            k = int(rng.integers(3, max(4, len(cell_idx))))
            chosen = rng.choice(cell_idx, size=min(k, len(cell_idx)), replace=False)
        else:
            chosen = cell_idx  # fill every empty cell -> full carton
        for ci in chosen:
            _, cx, cy, bw, bh = rows0[ci]
            crop, mask, _ = egg_crops[int(rng.integers(0, len(egg_crops)))]
            px_cx, px_cy = cx * W + rng.uniform(-0.04, 0.04) * bw * W, cy * H + rng.uniform(-0.05, 0.05) * bh * H
            target_w, target_h = bw * W * rng.uniform(0.80, 0.90), bh * H * rng.uniform(0.82, 0.92)
            eg, em = make_egg(crop, mask, target_w, target_h, rng.random() < 0.28, rng)
            box = paste(img, eg, em, px_cx, px_cy, rng)
            if box is None: continue
            x1, y1, x2, y2 = box
            rows[ci] = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
        sname = f'synth_{name}_{rep}'
        cv2.imwrite(str(OUT / 'images' / 'train' / f'{sname}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        save_labels(OUT / 'labels' / 'train' / f'{sname}.txt', rows)
        n_synth += 1

(OUT / 'data.yaml').write_text(
    f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: egg\n  1: empty_cell\n"
)
summary = {'synthetic_train_images': n_synth, 'real_train_images': len(train_names), 'egg_sources': len(egg_crops)}
import json
(OUT / 'synth_summary.json').write_text(json.dumps(summary, indent=1))
print(summary)
