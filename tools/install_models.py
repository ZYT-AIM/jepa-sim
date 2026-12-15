"""Verify the exact distribution before extracting or loading any tensors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from check_models import file_sha256

ROOT = Path(__file__).resolve().parents[1]
SHA256 = '33bdb3d7bf6240905c5234899f6167d2b30b1e00e510a0a69cdbbb0b2996e2e8'


def install(bundle, destination):
    destination = destination.resolve()
    if destination.exists() or destination.is_relative_to(ROOT):
        raise ValueError('Choose a new directory outside this checkout')
    if file_sha256(bundle) != SHA256:
        raise ValueError('Wrong bundle digest. Check that Git LFS downloaded the ZIP.')
    manifest = ROOT/'models/manifest.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/'weights'
        stage.mkdir()
        with zipfile.ZipFile(bundle) as archive:
            names = ['level_stats_1x_hf.pt', 'manifest.json', 'navsim.pt', 'uniad.pt']
            if sorted(archive.namelist()) != names:
                raise ValueError('Unexpected bundle contents')
            if json.loads(archive.read('manifest.json')) != json.loads(manifest.read_text()):
                raise ValueError('Bundle and source manifests differ')
            for name in names:
                archive.extract(name, stage)
        for model in ('uniad', 'navsim'):
            subprocess.run([sys.executable, '-B', str(ROOT/'tools/check_models.py'),
                            '--model', model, '--weights-dir', str(stage),
                            '--manifest', str(manifest)], check=True)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    install(args.bundle, args.destination)
