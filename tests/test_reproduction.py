import json
from pathlib import Path
import pytest
from triage.reproduction_data import verify_ids, require_workspace, source_archive
from scripts.reproduce_study import workspace_path, install_tapt


def test_workspace_cannot_escape_or_use_the_submission(tmp_path):
    for name in ['..', '../other', '/absolute', 'a/b', '']:
        with pytest.raises(ValueError): workspace_path(tmp_path, name)
    assert workspace_path(tmp_path, 'april').is_relative_to(tmp_path/'data/reproductions')
    with pytest.raises(PermissionError): require_workspace(tmp_path)


def test_partition_fingerprint_checks_order_and_membership(tmp_path):
    import hashlib
    path=tmp_path/'artifacts/reproduction_partitions.json';path.parent.mkdir()
    path.write_text(json.dumps({'x':{'n':2,'ordered_ids_sha256':hashlib.sha256(b'1\n2').hexdigest()}}))
    verify_ids(tmp_path,'x',[{'id':'1'},{'id':'2'}])
    with pytest.raises(ValueError): verify_ids(tmp_path,'x',[{'id':'2'},{'id':'1'}])
    with pytest.raises(ValueError): verify_ids(tmp_path,'x',[{'id':'1'}])


def test_supplied_archive_must_match_published_hash(tmp_path):
    from triage.locked_data import sha256
    cache=tmp_path/'cache';cache.mkdir();file=cache/'source.zip';file.write_bytes(b'original')
    source={'url':'https://example.org/source.zip','sha256':sha256(file),'bytes':8}
    root=tmp_path/'work';root.mkdir()
    assert source_archive(root,source,cache).read_bytes()==b'original'
    file.write_bytes(b'changed')
    with pytest.raises(ValueError): source_archive(tmp_path/'other',source,cache)


def test_tapt_install_rejects_archive_member_substitution(tmp_path):
    import zipfile
    from triage.locked_data import sha256
    bundle=tmp_path/'bad.zip'
    with zipfile.ZipFile(bundle,'w') as z:z.writestr('../escape.pt',b'x')
    (tmp_path/'artifacts').mkdir()
    (tmp_path/'artifacts/tapt_bundle.json').write_text(json.dumps({'sha256':sha256(bundle),'files':{'models/tapt.pt':'bad'}}))
    with pytest.raises(ValueError): install_tapt(tmp_path,bundle)
    assert not (tmp_path.parent/'escape.pt').exists()


def test_existing_workspace_is_never_overwritten(tmp_path):
    from scripts.reproduce_study import initialize
    root=workspace_path(tmp_path,'april');root.mkdir(parents=True)
    (root/'keep').write_text('existing')
    with pytest.raises(FileExistsError): initialize(tmp_path,'april','april',None,None)
    assert (root/'keep').read_text()=='existing'


def test_published_asset_protection_requires_fixed_checkpoint(tmp_path):
    from triage.followup_prepare import protect
    (tmp_path/'artifacts').mkdir()
    (tmp_path/'reproduction.json').write_text(json.dumps({'study':'april','purpose':'historical reproduction only'}))
    (tmp_path/'artifacts/followup_assets.json').write_text(json.dumps({'files':{'models/fixed.pt':'wrong'}}))
    with pytest.raises(ValueError,match='Frozen file changed'):protect(tmp_path)


def test_training_workspace_preserves_pinned_base_revision(tmp_path,monkeypatch):
    import scripts.reproduce_study as r
    monkeypatch.setattr(r,'git',lambda *args:None)
    for name in ['pyproject.toml','uv.lock','.gitignore','.gitattributes']:(tmp_path/name).write_text('')
    source=tmp_path/'reports/pretrained_model.json';source.parent.mkdir()
    source.write_text(json.dumps({'revision':'fixed-base-revision'}))
    work=r.initialize(tmp_path,'train','tapt',None,None)
    assert json.loads((work/'reports/pretrained_model.json').read_text())['revision']=='fixed-base-revision'


@pytest.mark.parametrize('folder',['april','tapt'])
def test_evidence_attributes_preserve_historical_bytes(tmp_path,folder):
    import shutil,subprocess
    source=Path(__file__).resolve().parents[1]
    shutil.copyfile(source/'.gitattributes',tmp_path/'.gitattributes')
    dest=tmp_path/'results'/folder;dest.mkdir(parents=True)
    attrs=source/'results'/folder/'.gitattributes'
    if attrs.exists():shutil.copyfile(attrs,dest/'.gitattributes')
    sample=dest/'sample.json';sample.write_bytes(b'{\r\n  "value": 1\r\n}\r\n')
    def git(*args):
        return subprocess.check_output(['git','-c','safe.directory='+tmp_path.as_posix(),*args],cwd=tmp_path,stderr=subprocess.PIPE)
    git('init')
    name=sample.relative_to(tmp_path).as_posix()
    assert git('hash-object','--path='+name,name)==git('hash-object','--no-filters',name)
