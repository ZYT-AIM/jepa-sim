"""Regression tests for the source-only release policy."""
import subprocess

import pytest

from check_release import inspect, issues


@pytest.mark.parametrize('name', ['artifacts/output.zip', 'weights.pt', 'docs/paper.pdf',
                                  'website/example.mp4', '.env', 'tools/demo.js'])
def test_unlisted_assets_are_rejected(tmp_path, name):
    path = tmp_path/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'placeholder')
    assert inspect(tmp_path)['status'] == 'fail'


def test_source_and_release_titles(tmp_path):
    path = tmp_path/'README.md'
    path.write_text('Version 1.0.1')
    assert inspect(tmp_path)['status'] == 'pass'
    host = '.'.join(map(str, [172, 20, 1, 9]))
    assert inspect(tmp_path, [host])['status'] == 'fail'
    path.write_text('oid ' + 'sha256:' + 'a'*64)
    assert inspect(tmp_path)['status'] == 'fail'
    path.write_text('link to https' + '://example.invalid')
    assert inspect(tmp_path)['status'] == 'fail'


@pytest.mark.parametrize('octets', [(10, 2, 3, 4), (192, 168, 1, 5), (172, 31, 4, 8)])
def test_private_network(octets):
    assert 'private_ip' in issues('.'.join(map(str, octets)))


def test_project_page_host():
    assert not list(issues('https://zyt-aim.github.io/jepa-sim/'))
    assert 'unapproved_host' in issues('https' + '://other.github.io/jepa-sim/')


def test_history_keeps_deleted_files(tmp_path):
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c',
                        'user.email=123+Fixture@' + 'users.noreply.github.com',
                        '-c', 'commit.gpgsign=false', *args], cwd=tmp_path, check=True)
    git('init', '-q')
    (tmp_path/'README.md').write_text('Example')
    (tmp_path/'sample.zip').write_text('placeholder')
    git('add', '.')
    git('commit', '-qm', 'Add sample')
    git('rm', 'sample.zip')
    git('commit', '-qm', 'Remove sample')
    report = inspect(tmp_path)
    assert report['commits'] == 2
    assert not any(item['check'] == 'email' for item in report['findings'])
    assert any(item['path'] == 'sample.zip' for item in report['findings'])


def test_archive_and_external_policy(tmp_path):
    import zipfile
    from check_release import inspect_archive
    archive = tmp_path/'candidate.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('README.md', 'demo')
    baseline = inspect_archive(archive)
    assert baseline['status'] == 'pass'
    assert inspect_archive(archive, terms=['DEMO'])['status'] == 'fail'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('README.md', 'changed')
    assert inspect_archive(archive, baseline=baseline)['status'] == 'fail'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../README.md', 'demo')
    with pytest.raises(ValueError):
        inspect_archive(archive)


def test_numeric_and_location_checks(tmp_path):
    p = tmp_path/'tools'
    p.mkdir()
    for value in (list(range(110)), [dict(yaw=1, p=[2, 3], plan=[])]*3):
        (p/'data.py').write_text('data = ' + repr(value))
        assert inspect(tmp_path)['status'] == 'fail'
    for value in ('host.' + 'lan', 'fd' + '00::5', '/data/' + 'users/demo', 'env' + 'setup.sh'):
        assert list(issues(value))


def test_reviewed_images_are_bound_to_path_and_content(tmp_path):
    from pathlib import Path
    from check_release import REVIEWED_IMAGES

    root = Path(__file__).resolve().parents[1]
    for name in REVIEWED_IMAGES:
        target = tmp_path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root/name).read_bytes())
    assert inspect(tmp_path)['status'] == 'pass'
    badge = tmp_path/'docs/assets/badges/cite.png'
    badge.with_name('unknown.png').write_bytes(badge.read_bytes())
    badge.write_bytes(badge.read_bytes() + b'extra')
    checks = {item['check'] for item in inspect(tmp_path)['findings']}
    assert {'image_digest_mismatch', 'outside_source_allowlist'} <= checks


def test_unreviewed_site_data(tmp_path):
    site = tmp_path/'website'
    site.mkdir()
    (site/'data.js').write_text('window.JEPA_DATA = {};')
    (site/'app.js').write_text('const scene = {"tracks": []};')
    checks = {item['check'] for item in inspect(tmp_path)['findings']}
    assert {'unreviewed_benchmark_data', 'embedded_scene'} <= checks


def test_reject_wrong_bundle(tmp_path):
    from install_models import install
    bundle = tmp_path/'unknown.zip'
    bundle.write_bytes(b'placeholder')
    with pytest.raises(ValueError, match='digest'):
        install(bundle, tmp_path/'output')
    assert not (tmp_path/'output').exists()
