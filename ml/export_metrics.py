"""Export the trained YOLO26n checkpoint to ONNX and write models/metrics.json.

Usage: python ml/export_metrics.py --run runs/final --out models
"""
import argparse, json, shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'runs' / 'final'))
    ap.add_argument('--data', default=str(ROOT / 'dataset_synth' / 'data.yaml'))
    ap.add_argument('--out', default=str(ROOT / 'models'))
    ap.add_argument('--imgsz', type=int, default=512)
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = run / 'weights' / 'best.pt'
    model = YOLO(str(best))

    # ONNX export (CPU-friendly static shapes)
    onnx_path = model.export(format='onnx', imgsz=args.imgsz, opset=17, simplify=True, dynamic=False)
    onnx_path = Path(onnx_path)
    shutil.copy2(onnx_path, out / 'best.onnx')
    shutil.copy2(best, out / 'best.pt')

    # Evaluate on val and test with the PyTorch model (same preprocessing as training)
    metrics = {'model_name': 'YOLO26n', 'weights': 'yolo26n.pt (fine-tuned)', 'input_size': args.imgsz, 'classes': {}}
    for split in ('val', 'test'):
        m = model.val(data=args.data, split=split, imgsz=args.imgsz, batch=8, device='cpu', workers=0, plots=True, project=str(run / 'eval'), name=split, exist_ok=True, verbose=False)
        metrics[split] = {
            'images': int(getattr(m.box, 'nc', 0) and len(m.ap_class_index) and 0) or None,
            'instances': None,
            'precision': round(float(m.box.mp), 4),
            'recall': round(float(m.box.mr), 4),
            'map50': round(float(m.box.map50), 4),
            'map50_95': round(float(m.box.map), 4),
            'maps': [round(float(v), 4) for v in m.box.maps],
            'ap50': [round(float(v), 4) for v in m.box.ap50],
            'ap50_95': [round(float(v), 4) for v in m.box.ap],
            'per_class': {name: {'map50': round(float(m.box.maps[i]), 4), 'index': i} for i, name in enumerate(model.names.values())},
        }
        # dataset sizes
        import yaml
        d = yaml.safe_load(open(args.data, encoding='utf-8'))
        img_dir = Path(d['path']) / d[split]
        metrics[split]['images'] = len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.png')))
        metrics[split]['instances'] = sum(len([l for l in (img_dir.parent.parent / 'labels' / split / (p.stem + '.txt')).read_text().splitlines() if l.strip()]) for p in img_dir.glob('*.jpg'))
        # copy plots for documentation
        for fname in ('confusion_matrix.png', 'confusion_matrix_normalized.png', 'PR_curve.png', 'P_curve.png', 'R_curve.png', 'F1_curve.png'):
            src = run / 'eval' / split / fname
            if src.exists():
                dst = ROOT / 'docs' / 'training' / f'{split}_{fname}'
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    # classes from test set
    mtest = metrics['test']
    for i, name in enumerate(model.names.values()):
        metrics['classes'][name] = {
            'id': i,
            'ap50': mtest['ap50'][i] if i < len(mtest['ap50']) else None,
            'ap50_95': mtest['ap50_95'][i] if i < len(mtest['ap50_95']) else None,
            'map50': mtest['maps'][i] if i < len(mtest['maps']) else None,
        }
    metrics['dataset'] = {'real_photos': 20, 'train': 12, 'val': 4, 'test': 4, 'synthetic_train': 12, 'class_names': {str(k): v for k, v in model.names.items()}}
    (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
