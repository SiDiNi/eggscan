"""Train YOLO26n on the EggScan dataset.

Usage: python ml/train.py --data dataset/data.yaml --name baseline --epochs 120
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'dataset' / 'data.yaml'))
    ap.add_argument('--model', default='yolo26n.pt')
    ap.add_argument('--name', default='baseline')
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr0', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=2,
        project=str(ROOT / 'runs'),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        optimizer='AdamW',
        lr0=args.lr0,
        lrf=0.01,
        warmup_epochs=3.0,
        cos_lr=True,
        patience=80,
        cache='ram',
        amp=False,
        plots=True,
        verbose=True,
        # augmentation (dataset is tiny: 12 train photos)
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.35,
        degrees=12.0,
        translate=0.08,
        scale=0.55,
        shear=2.0,
        perspective=0.0005,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.7,
        close_mosaic=20,
        mixup=0.0,
        erasing=0.15,
    )
    metrics = model.val(data=args.data, split='val', imgsz=args.imgsz, batch=args.batch, device='cpu', plots=True)
    print('VAL mAP50', float(metrics.box.map50), 'mAP50-95', float(metrics.box.map))
    metrics_t = model.val(data=args.data, split='test', imgsz=args.imgsz, batch=args.batch, device='cpu', plots=True)
    print('TEST mAP50', float(metrics_t.box.map50), 'mAP50-95', float(metrics_t.box.map))
    for i, n in enumerate(model.names.values()):
        try:
            print(f'TEST {n}: mAP50={float(metrics_t.box.maps[i]):.4f} AP50={float(metrics_t.box.ap50[i]):.4f}')
        except Exception:
            pass


if __name__ == '__main__':
    main()
