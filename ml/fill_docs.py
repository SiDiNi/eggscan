"""Fill {{TOKENS}} in docs with real metrics from models/metrics.json and docs/training/size_check.json."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / 'models' / 'metrics.json').read_text(encoding='utf-8'))
s = json.loads((ROOT / 'docs' / 'training' / 'size_check.json').read_text(encoding='utf-8'))
ann = json.loads((ROOT / 'dataset' / 'annotation_summary.json').read_text(encoding='utf-8'))
f2 = lambda v: f'{v:.2f}' if isinstance(v, (int, float)) else '—'
f3 = lambda v: f'{v:.3f}' if isinstance(v, (int, float)) else '—'
val, test = m['val'], m['test']
cls = m['classes']
eggs = sum(v[1] for v in ann.values())
empty = sum(v[2] for v in ann.values())
sizes = [0]
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    sizes[0] = int(sys.argv[1])
tokens = {
    'VAL_P': f3(val['precision']), 'VAL_R': f3(val['recall']), 'VAL_MAP50': f3(val['map50']), 'VAL_MAP': f3(val['map50_95']),
    'TEST_P': f3(test['precision']), 'TEST_R': f3(test['recall']), 'TEST_MAP50': f3(test['map50']), 'TEST_MAP': f3(test['map50_95']),
    'TEST_EGG_AP50': f3(cls['egg']['ap50']), 'TEST_EMPTY_AP50': f3(cls['empty_cell']['ap50']),
    'TOTAL_INSTANCES': str(s['gt_objects']), 'TOTAL_EGGS': str(eggs), 'TOTAL_EMPTY': str(empty),
    'SIZE_N': str(s['matched']), 'SIZE_W': f"{s['mean_abs_error_width_pct']} %", 'SIZE_H': f"{s['mean_abs_error_height_pct']} %",
    'SIZE_CHECK': f"средняя абсолютная ошибка размеров составила {s['mean_abs_error_width_pct']} % по ширине и {s['mean_abs_error_height_pct']} % по высоте (совпало {s['matched']} из {s['gt_objects']} объектов, IoU ≥ 0,5)",
    'SIZE_CHECK_ABS': f"{s['mean_abs_error_pct']} % по ширине и высоте вместе",
    'TRAIN_MIN': str(sizes[0]), 'SERVER_LATENCY': '{{LATENCY}}',
}
# error analysis summary from size_check per image
lines = []
for name, v in s['per_image'].items():
    e, p = v['expected'], v['predicted']
    parts = [f"{name}: ожидалось {e['eggs']} яиц / {e['empty_cells']} пустых, найдено {p['eggs']} / {p['empty_cells']}"]
    if v['missed']:
        parts.append('пропущено ' + ', '.join(('яйцо' if c == 0 else 'ячейка') + f' (IoU {iou})' for c, iou in v['missed']))
    if v['false_pos']:
        parts.append('лишние ' + ', '.join(('яйцо' if c == 0 else 'ячейка') + f' ({conf})' for c, conf in v['false_pos']))
    lines.append('; '.join(parts))
tokens['ERROR_ANALYSIS'] = '. '.join(lines) + '.'
files = [ROOT / 'README.md', ROOT / 'docs' / 'report' / 'Пояснительная_записка.md', ROOT / 'docs' / 'report' / 'Презентация_разработчика.md']
for f in files:
    t = f.read_text(encoding='utf-8')
    for k, v in tokens.items():
        if k == 'SERVER_LATENCY':
            continue
        t = t.replace('{{' + k + '}}', v)
    f.write_text(t, encoding='utf-8')
    left = re.findall(r'\{\{[A-Z0-9_]+\}\}', t)
    print(f.name, 'left:', left)
