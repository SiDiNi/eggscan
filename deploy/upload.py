"""Build a tar.gz bundle of the EggScan app and upload it to the server via SFTP.

Usage: python deploy/upload.py
Requires env RHOST/RUSER/RPASS or defaults from C:\\Users\\user\\AppData\\Local\\Temp\\opencode\\remote.py
"""
import io, os, sys, tarfile, time
from pathlib import Path
import paramiko

ROOT = Path(__file__).resolve().parents[1]
HOST = os.environ.get('RHOST', '191.44.110.12')
USER = os.environ.get('RUSER', 'root')
PW = os.environ.get('RPASS', '8d1l1dxAhyj2')

INCLUDE = [
    'backend', 'frontend', 'models/best.onnx', 'models/best.pt', 'models/metrics.json',
    'docs/API.md', 'docs/training', 'docs/report', 'deploy/eggscan.service', 'deploy/nginx-eggscan.conf',
    'README.md', 'ml', 'dataset/data.yaml', 'dataset/annotation_summary.json', 'dataset_synth/data.yaml',
    'dataset_synth/synth_summary.json', 'requirements-dev.txt',
]
SKIP_PARTS = {'__pycache__', '.pytest_cache', 'node_modules'}


def build_bundle(path: Path):
    n = 0
    with tarfile.open(path, 'w:gz') as tf:
        for item in INCLUDE:
            p = ROOT / item
            if not p.exists():
                continue
            if p.is_file():
                tf.add(p, arcname=p.relative_to(ROOT).as_posix())
                n += 1
            else:
                for sub in sorted(p.rglob('*')):
                    if sub.is_file() and not (SKIP_PARTS & set(sub.parts)):
                        tf.add(sub, arcname=sub.relative_to(ROOT).as_posix())
                        n += 1
    return n


def main():
    bundle = Path(os.environ.get('TEMP', '.')) / 'eggscan_bundle.tar.gz'
    n = build_bundle(bundle)
    print('bundle', bundle, round(bundle.stat().st_size / 1e6, 2), 'MB, files:', n)
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PW, timeout=20, look_for_keys=False, allow_agent=False)
    sftp = c.open_sftp()
    sftp.put(str(bundle), '/tmp/eggscan_bundle.tar.gz')
    sftp.close()
    stdin, out, err = c.exec_command('mkdir -p /opt/eggscan && tar -xzf /tmp/eggscan_bundle.tar.gz -C /opt/eggscan && ls /opt/eggscan', timeout=120)
    print(out.read().decode('utf-8', 'replace'))
    e = err.read().decode('utf-8', 'replace')
    if e.strip():
        print('STDERR:', e)
    c.close()
    print('uploaded at', time.strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    main()
