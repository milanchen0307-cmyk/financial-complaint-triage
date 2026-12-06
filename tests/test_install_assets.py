import hashlib
import json
import zipfile

import pytest
from scripts.install_assets import install


def bundle(tmp_path, entries):
    root = tmp_path/'project'
    (root/'artifacts').mkdir(parents=True)
    archive = tmp_path/'assets.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name, data in entries.items(): z.writestr(name, data)
    files = {'models/weights.pt': hashlib.sha256(b'weights').hexdigest()}
    (root/'artifacts/frozen_manifest.json').write_text(json.dumps({'files':files}))
    (root/'artifacts/model_bundle.json').write_text(json.dumps({
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(), 'contents':list(files)}))
    return root, archive


def test_install_verified_assets_and_allow_identical_reinstall(tmp_path):
    root, archive = bundle(tmp_path, {'models/weights.pt': b'weights'})
    install(root, archive)
    install(root, archive)
    assert (root/'models/weights.pt').read_bytes() == b'weights'


@pytest.mark.parametrize('entries', [
    {'../escape.pt': b'weights'}, {'models/weights.pt': b'wrong'},
    {'models/weights.pt':b'weights', 'extra.txt':b'unexpected'}])
def test_invalid_bundle_writes_no_model_files(tmp_path, entries):
    root, archive = bundle(tmp_path, entries)
    with pytest.raises(ValueError): install(root, archive)
    assert not (root/'models/weights.pt').exists()


def test_install_refuses_modified_existing_asset(tmp_path):
    root, archive = bundle(tmp_path, {'models/weights.pt':b'weights'})
    (root/'models').mkdir()
    (root/'models/weights.pt').write_bytes(b'changed')
    with pytest.raises(FileExistsError): install(root, archive)
    assert (root/'models/weights.pt').read_bytes() == b'changed'
