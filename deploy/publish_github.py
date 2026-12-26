"""Create GitHub repo (if missing) and push current branch using stored git credentials.
Never prints the token.
"""
import json, os, subprocess, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cred():
    p = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n', capture_output=True, text=True, cwd=str(ROOT))
    d = {}
    for line in p.stdout.splitlines():
        if '=' in line:
            k, v = line.split('=', 1); d[k] = v
    return d


def api(url, token, method='GET', data=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(data).encode() if data is not None else None,
                                 headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json', 'User-Agent': 'eggscan-publisher', 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode() or '{}')
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try: body = json.loads(body)
        except Exception: pass
        return e.code, body


def main():
    c = cred()
    token, user = c.get('password'), c.get('username')
    if not token:
        print('no token'); sys.exit(1)
    st, me = api('https://api.github.com/user', token)
    print('auth', st, me.get('login') if isinstance(me, dict) else me)
    login = me.get('login', user)
    repo = 'eggscan'
    st, info = api(f'https://api.github.com/repos/{login}/{repo}', token)
    if st == 404:
        st, info = api('https://api.github.com/user/repos', token, 'POST', {
            'name': repo, 'description': 'EggScan — YOLO26n детектор яиц и пустых ячеек в упаковке (FastAPI + ONNX Runtime + веб-интерфейс)',
            'homepage': 'https://eggscan.vorune.shop', 'private': False, 'has_issues': True, 'has_wiki': False, 'auto_init': False})
        print('create repo', st)
    else:
        print('repo exists', st)
    if st not in (200, 201):
        print('repo error', info); sys.exit(1)
    full = info.get('full_name') or f'{login}/{repo}'
    # topics + homepage
    api(f'https://api.github.com/repos/{full}/topics', token, 'PUT', {'names': ['yolo26', 'yolov26', 'object-detection', 'egg-detection', 'fastapi', 'onnxruntime', 'computer-vision', 'ultralytics', 'python']})
    api(f'https://api.github.com/repos/{full}', token, 'PATCH', {'homepage': 'https://eggscan.vorune.shop', 'description': 'EggScan — YOLO26n детектор яиц и пустых ячеек в упаковке (FastAPI + ONNX Runtime + веб-интерфейс)'})

    def git(*a, env=None, check=True):
        e = dict(os.environ); e['GIT_TERMINAL_PROMPT'] = '0'
        if env: e.update(env)
        r = subprocess.run(['git', *a], cwd=str(ROOT), capture_output=True, text=True, env=e)
        if check and r.returncode != 0:
            print('git', a[0], 'failed:', (r.stderr or r.stdout).replace(token, '***')[-500:])
        return r

    if not (ROOT / '.git').exists():
        git('init', '-b', 'main')
    git('config', 'user.name', 'Dmytry')
    git('config', 'user.email', 'mironecdmitry@gmail.com')
    git('add', '-A')
    r = git('commit', '-m', 'EggScan: YOLO26n egg/empty-cell detector, FastAPI+ONNX backend, web UI, docs', check=False)
    print('commit', r.returncode, (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else '')
    # push via one-time auth header
    r = git('-c', f'http.https://github.com/.extraheader=AUTHORIZATION: basic {__import__("base64").b64encode(("x-access-token:" + token).encode()).decode()}', 'push', '-u', f'https://github.com/{full}.git', 'HEAD:main', '--force')
    print('push rc', r.returncode)
    print((r.stderr or r.stdout).replace(token, '***')[-600:])
    git('remote', 'remove', 'origin', check=False)
    git('remote', 'add', 'origin', f'https://github.com/{full}.git')
    st, info = api(f'https://api.github.com/repos/{full}', token)
    print('repo url', info.get('html_url'), 'default_branch', info.get('default_branch'), 'size_kb', info.get('size'))


if __name__ == '__main__':
    main()
