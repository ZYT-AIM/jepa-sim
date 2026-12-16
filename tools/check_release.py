"""Audit a source-only distribution, including ignored files and reachable Git objects."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
import stat
import unicodedata
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
# Pin the exact bytes of each visually reviewed figure and badge.
REVIEWED_IMAGES = {
    'docs/assets/badges/cite.png': 'bd532177d1923bb82853f5e70af4177d00a683d16f714800c629ad21843f65a4',
    'docs/assets/badges/demo.png': '167484508a503809add27452338d5ff6e417d59b526a35140543b5c77842a9f1',
    'docs/assets/badges/models.png': '44f7c7bbb7c8d9c3a87835a7d6fa015669d879af652be01ecc87dd6344ab17c7',
    'docs/assets/badges/paper.png': '010c56e0ac41fcc5872ff2f413b6d57e1df6489dc56eb730f41290eaa1081ee6',
    'docs/assets/badges/project-page.png': '94cfcdbaf07b35dc0a37cad3689788f54d1d097b0c2945d0b7060b4eafd223eb',
    'docs/assets/badges/supplement.png': 'da1c454e692718b6682c0e107c147b364060a62a43baa69cefc9f09d1a988f71',
    'docs/assets/interfaces-figure-s2.png': '5e48598d2a0c2c64570e138a12393742b161b1c7fa0d4b61a3a311baf7332a7c',
    'docs/assets/method-figure2.png': 'a06b544a10286b11988a9a92b2ad48e8ac2e6b600e1692ffb37ba1eed6ba19d0',
    'website/assets/feature-evidence.png': 'aac04ca3f30eba7cb597a9a7bc07b754a3a46c32d33a5223bba7876129b7c37e',
}
HOSTS = {'arxiv.org', 'huggingface.co', 'mmcv.readthedocs.io', 'pytorch.org',
         'www.apache.org', 'www.nuscenes.org', 'github.com', 'zyt-aim.github.io'}
RULES = {
    'private_ip': r'(?<![\d.])(?:(?:10|127|0)\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254)\.\d{1,3}\.\d{1,3}(?![\d.])',
    'private_host': r'[\w-]+(?:intra|\.i[n]ternal|\.intra|\.corp|\.local|\.lan)(?:\.com)?\b|git@[\w.-]+:',
    'local_path': r'/cpfs\d*/|[a-z]:[\\/](?:users|workspace)[\\/]|/(?:home|root|mnt|data/users|opt/sdk)/[\w.-]+(?:/|\b)',
    'email': r'[\w.+-]+@[\w.-]+\.[a-z]{2,}\b',
    'private_label': r'(?<![a-z])(?:p{2}u|d[s]w)(?![a-z])|[-_.]internal\b|\bin[- ]house\b|road[- ]test|intr[a]net|company[D]emo|replay[-_]data|source[_]sha256',
    'private_ipv6': r'(?i)(?<![\w:])(?:f[cd][a-f0-9]{2}|fe[89ab][a-f0-9]):[a-f0-9:]*:',
    'local_runtime': r'envsetup[.]sh|runtime_code[_]base|source[_]snapshot',
    'credential': r'gh[pousr]_[a-z0-9]{30,}|github_pat_[\w]{35,}|glpat-[\w-]{16,}|(?:AKIA|LTAI)[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:password|api[_-]?key|access[_-]?token)\s*[:=]\s*["\x27][^"\x27\s]{6,}',
    'embedded_data': r'base64[,]|oid[ ]sha256:|git-lfs\.github\.com/spec|[a-z0-9+/]{512,}',
}
PATTERNS = {k: re.compile(v, re.I) for k, v in RULES.items()}


def issues(value):
    value = unicodedata.normalize('NFKC', unquote(value))
    if re.search(r'[\u200b-\u200f\u202a-\u202e\u2066-\u2069]', value):
        yield 'hidden_unicode'
    for key, rx in PATTERNS.items():
        if rx.search(value):
            yield key
    for domain in re.findall(r'(?i)(?<![\w.-])(?:[\w-]+\.)+(?:com|cn|net|corp|intra)\b', value):
        if domain.lower() not in HOSTS and domain.lower() != 'users.noreply.github.com':
            yield 'unapproved_domain'
    # SVG namespace declarations identify the XML vocabulary, without a network request.
    value = value.replace('xmlns="http' + '://www.w3.org/2000/svg"', '').replace(
        "xmlns='http" + "://www.w3.org/2000/svg'", '').replace(
        'const ns = "http' + '://www.w3.org/2000/svg";', '')
    for host in re.findall(r'(?i)\b[a-z][a-z0-9+.-]*://([^/\s]+)', value):
        if host.lower() not in HOSTS:
            yield 'unapproved_host'


def allowed(name):
    if name in REVIEWED_IMAGES:
        return True
    if name in {'models/manifest.json', 'website/data.js', 'website/app.js', 'website/evidence.js',
                'website/simulation.js', 'website/styles.css', 'website/evidence.css', 'website/favicon.svg'}:
        return True
    if name in {'.gitattributes', '.gitignore', 'README.md', 'THIRD_PARTY_NOTICES.md', 'requirements-core.txt',
                'website/index.html', 'navsim/configs/mini_smoke.yaml', 'navsim/README.md',
                'uniad/README.md', 'models/README.md', 'docs/README_REPRODUCTION.md',
                'licenses/UniAD-Apache-2.0.txt', 'licenses/V-JEPA2-MIT.txt'}:
        return True
    return bool(re.fullmatch(r'(?:uniad|navsim|tools)/(?:[\w-]+/)*[\w-]+\.py', name))


def inspect(root, titles=(), terms=(), baseline=None):
    terms = tuple(unicodedata.normalize('NFKC', s.strip()).casefold() for s in terms if s.strip())

    def detect(text):
        yield from issues(text)
        if terms:
            text = unicodedata.normalize('NFKC', unquote(text)).casefold()
            if any(term in text for term in terms):
                yield 'restricted_term'

    root = Path(root).resolve()
    inventory, findings, seen = [], [], set()

    def flag(name, key, line=None):
        findings.append(dict(path=name, check=key, line=line))

    def scan(name, text):
        for i, line in enumerate(text.splitlines(), 1):
            for key in detect(line):
                flag(name, key, i)

    def check(name, data):
        scan(name, name)
        if name in REVIEWED_IMAGES:
            if hashlib.sha256(data).hexdigest() != REVIEWED_IMAGES[name]:
                flag(name, 'image_digest_mismatch')
            return
        if not allowed(name):
            flag(name, 'outside_source_allowlist')
        if len(data) > 2_000_000 or b'\0' in data:
            flag(name, 'binary_or_oversize')
            return
        try:
            text = data.decode('utf-8')
        except UnicodeError:
            flag(name, 'binary')
            return
        scan(name, text)
        if name == 'website/data.js':
            normalized = text.replace('\r\n', '\n').encode()
            if hashlib.sha256(normalized).hexdigest() != '599193dd142c154e8416f0e4f23096bbe9ef5d8057639872b33e5b1ab9684931':
                flag(name, 'unreviewed_benchmark_data')
        if name.startswith('website/') and re.search(
                r'(?i)\b(?:tracks|referenceYaw|agents|egoPositions)\s*["\x27]?\s*:\s*[\[{]', text):
            flag(name, 'embedded_scene')
        if name.endswith('.py'):
            try:
                compile(text, name, 'exec')
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, ast.Dict):
                        keys = {k.value for k in node.keys if isinstance(k, ast.Constant)}
                        if len(keys & {'yaw', 'p', 'speed', 'plan', 'agents', 'referenceYaw'}) >= 3:
                            flag(name, 'embedded_scene', node.lineno)
                    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 8:
                        if sum(isinstance(n, ast.Constant) and type(n.value) in (int, float)
                               for n in ast.walk(node)) >= 96:
                            flag(name, 'numeric_dataset', node.lineno)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        for key in detect(node.value):
                            flag(name, key, node.lineno)
            except SyntaxError as exc:
                flag(name, 'python_syntax', exc.lineno)

    def walk(folder):
        for p in sorted(folder.iterdir()):
            if p == root/'.git':
                continue
            name = p.relative_to(root).as_posix()
            if p.is_symlink() or getattr(p, 'is_junction', lambda: False)():
                flag(name, 'link')
            elif p.is_dir():
                walk(p)
            elif p.is_file():
                size = p.stat().st_size
                if size > 2_000_000:
                    flag(name, 'oversize')
                    continue
                data = p.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                inventory.append(dict(path=name, bytes=size, sha256=digest))
                seen.add((name, digest))
                check(name, data)
            else:
                flag(name, 'special_file')

    walk(root)
    if baseline is not None:
        expected = {v['path']: v['sha256'] for v in baseline['inventory']}
        current = {v['path']: v['sha256'] for v in inventory}
        for name in sorted(set(current) | set(expected)):
            if current.get(name) != expected.get(name):
                flag(name, 'inventory_mismatch')
    if not inventory:
        flag('.', 'empty_distribution')
    for i, title in enumerate(titles):
        scan(f'release-{i}', title)
    commits = 0
    if (root/'.git').exists():
        def git(*args):
            return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=root)
        if git('rev-parse', '--is-shallow-repository').strip() != b'false':
            flag('.git', 'shallow_history')
        if git('tag', '--list'):
            flag('.git', 'review_tags_separately')
        if git('status', '--porcelain', '--untracked-files=all'):
            flag('.git', 'uncommitted_changes')
        scan('refs', git('for-each-ref', '--format=%(refname)%0a%(taggeremail)%0a%(contents)').decode())
        blobs = {}
        for revision in git('rev-list', '--all').decode().splitlines():
            commits += 1
            info = git('show', '-s', '--format=%an%n%ae%n%cn%n%ce%n%B', revision).decode()
            fields = info.split('\n', 4)
            for i in (1, 3):
                # GitHub masks author addresses with an account ID and username.
                if re.fullmatch(r'(?:noreply|[0-9]+\+[A-Za-z0-9-]+)@users\.noreply\.github\.com', fields[i]):
                    fields[i] = ''
            scan(revision, '\n'.join(fields))
            for record in git('ls-tree', '-rz', revision).split(b'\0'):
                if not record:
                    continue
                meta, name = record.decode().split('\t', 1)
                mode, kind, oid = meta.split()
                if kind != 'blob' or mode not in {'100644', '100755'}:
                    flag(name, 'nonregular_git_entry')
                elif (name == 'jepasim-models-v1.0.0.zip' and
                      hashlib.sha256(f'{revision}:{oid}'.encode()).hexdigest() ==
                      '8569403b41b12f3d85f7168c5a15331b25276373628f9610cc9aa7c95f2d4a99'):
                    # Only this reviewed LFS pointer in the dedicated model commit.
                    # The installer verifies the actual payload independently.
                    continue
                else:
                    blobs.setdefault(oid, set()).add(name)
        if blobs:
            with subprocess.Popen(['git', '--no-replace-objects', 'cat-file', '--batch'],
                                  cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                for oid, names in blobs.items():
                    proc.stdin.write((oid+'\n').encode())
                    proc.stdin.flush()
                    header = proc.stdout.readline().split()
                    size = int(header[2])
                    if size > 2_000_000:
                        flag(oid, 'oversize_history')
                        proc.terminate()
                        break
                    data = proc.stdout.read(size)
                    if len(data) != size or proc.stdout.read(1) != b'\n':
                        raise RuntimeError('Incomplete Git object')
                    digest = hashlib.sha256(data).hexdigest()
                    for name in names:
                        if (name, digest) not in seen:
                            check(name, data)
                proc.stdin.close()
    return dict(status='fail' if findings else 'pass', files=len(inventory), commits=commits,
                python_files=sum(x['path'].endswith('.py') for x in inventory),
                findings=findings, inventory=inventory)


def inspect_archive(path, **options):
    """Read a flat source ZIP independently of the checkout, with bounded expansion."""
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as archive:
        root = Path(tmp)
        seen = set()
        total = 0
        for item in archive.infolist():
            name = item.filename
            total += item.file_size
            if (len(seen) >= 3000 or total > 32_000_000 or item.file_size > 2_000_000
                    or stat.S_ISLNK(item.external_attr >> 16) or name.casefold() in seen
                    or any(part in ('', '.', '..', '.git') or part.endswith((' ', '.'))
                           for part in name.rstrip('/').casefold().split('/'))
                    or ':' in name or chr(92) in name):
                raise ValueError('Invalid, duplicate or oversized archive member')
            seen.add(name.casefold())
            if item.is_dir():
                continue
            if not allowed(name):
                raise ValueError('Unlisted archive member')
            dest = root/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(item))
        return inspect(root, **options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--release-title', action='append', default=[])
    parser.add_argument('--terms', type=Path, help='External restricted terms, one per line')
    parser.add_argument('--baseline', type=Path, help='Previously reviewed JSON file inventory')
    parser.add_argument('--archive', type=Path, help='Inspect a source ZIP instead of the checkout')
    args = parser.parse_args()
    options = dict(titles=args.release_title)
    for option in (args.terms, args.baseline):
        if option and option.resolve().is_relative_to(args.root.resolve()):
            parser.error('Keep review inputs outside the source tree')
    if args.terms:
        options['terms'] = args.terms.read_text(encoding='utf-8-sig').splitlines()
    if args.baseline:
        options['baseline'] = json.loads(args.baseline.read_text(encoding='utf8'))
    result = inspect_archive(args.archive, **options) if args.archive else inspect(args.root, **options)
    if args.report:
        if args.report.resolve().is_relative_to(args.root.resolve()):
            parser.error('Write reports outside the candidate directory')
        args.report.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    result.pop('inventory')
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result['findings'])))
