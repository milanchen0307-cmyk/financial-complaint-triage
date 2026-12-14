"""Install the supplied frozen model bundle after verifying every checksum."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install(root, archive, *, tapt=False):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    if tapt:
        bundle = json.loads((root/'artifacts/tapt_bundle.json').read_text())
        pinned = json.loads((root/'results/april/model_manifest.json').read_text())
        model = pinned['models']['tapt']
        files = {model: pinned['files'][model]}
        if bundle['files'] != files:
            raise ValueError('TAPT bundle does not match the April checkpoint')
    else:
        bundle = json.loads((root/'artifacts/model_bundle.json').read_text())
        files = json.loads((root/'artifacts/frozen_manifest.json').read_text())['files']
        if set(bundle['contents']) != set(files):
            raise ValueError('Bundle manifest does not match the frozen assets')
    if digest(archive) != bundle['sha256']:
        raise ValueError('Bundle checksum mismatch')
    # Stage all files before changing the installation. Never overwrite other weights.
    with tempfile.TemporaryDirectory(prefix='triage-assets-', dir=root) as staging:
        staging = Path(staging)
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(files) or set(z.namelist()) != set(files):
                raise ValueError('Bundle contains missing or unexpected files')
            for name, expected in files.items():
                target = (root/name).resolve()
                if not name.startswith('models/') or not target.is_relative_to(root):
                    raise ValueError('Unsafe asset path')
                staged = staging/name
                if not staged.resolve().is_relative_to(staging):
                    raise ValueError('Unsafe staging path')
                staged.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as source, staged.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
                if digest(staged) != expected:
                    raise ValueError('Asset checksum mismatch')
                if target.exists() and digest(target) != expected:
                    raise FileExistsError('A different model asset already exists; use a fresh checkout')
        for name in files:
            target = root/name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging/name).replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--tapt', action='store_true', help='Install the separate research checkpoint')
    args = parser.parse_args()
    install(Path(__file__).resolve().parents[1], args.bundle, tapt=args.tapt)
    print('Verified frozen model assets are ready.')


if __name__ == '__main__': main()
