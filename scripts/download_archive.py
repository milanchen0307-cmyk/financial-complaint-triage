"""Download one official CFPB archive with a provenance manifest."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
import zipfile

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    args = parser.parse_args()
    if urlparse(args.url).hostname != 'files.consumerfinance.gov':
        parser.error('Use an official CFPB file URL.')
    root = Path(__file__).resolve().parents[1]
    target = root / 'data/raw' / Path(urlparse(args.url).path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_suffix('.part')
        with requests.get(args.url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with partial.open('wb') as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        partial.replace(target)
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f'Archive CRC failure: {bad}')
        members = [{'name': x.filename, 'bytes': x.file_size} for x in archive.infolist()]
    with target.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = dict(url=args.url, verified_at=datetime.now(timezone.utc).isoformat(),
                    bytes=target.stat().st_size, sha256=digest, members=members)
    path = root / 'reports' / (target.stem + '.manifest.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
