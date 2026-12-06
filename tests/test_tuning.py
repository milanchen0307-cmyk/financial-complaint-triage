import json
import hashlib
from pathlib import Path
import pytest
from triage.tuning import load_tuning_splits, choose_run, reserve_run_directory


def fixture(tmp_path):
    path=tmp_path/'data/processed/tuning_train_validation.json'
    path.parent.mkdir(parents=True)
    obj=dict(labels=['a','b'],train=[dict(id='1',date='2024-10-01',label='a',text='a'),
                                    dict(id='2',date='2024-10-02',label='b',text='b')],
             validation=[dict(id='3',date='2024-12-01',label='b',text='b')],provenance={})
    path.write_text(json.dumps(obj))
    return path,obj


def test_loader_uses_only_materialized_train_validation(tmp_path,monkeypatch):
    path,obj=fixture(tmp_path)
    original=Path.read_text
    def guarded(p,*args,**kwargs):
        assert p==path, 'Tuning accessed an unapproved input'
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',guarded)
    parts,labels,provenance=load_tuning_splits(tmp_path)
    assert set(parts)=={'train','validation'} and labels==['a','b']
    assert len(provenance['tuning_input_sha256'])==64


@pytest.mark.parametrize('kind',['evaluation','overlap','chronology','label'])
def test_loader_rejects_contamination(tmp_path,kind):
    path,obj=fixture(tmp_path)
    if kind=='evaluation': obj['pilot_evaluation']=[]
    if kind=='overlap': obj['validation'][0]['id']='1'
    if kind=='chronology': obj['validation'][0]['date']='2024-01-01'
    if kind=='label': obj['validation'][0]['label']='unknown'
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError): load_tuning_splits(tmp_path)


def test_selection_only_uses_validation_macro_f1_and_prespecified_order():
    runs=[dict(run_id='control',validation_macro_f1=.65,accuracy=.7,evaluation_score=0),
          dict(run_id='slow',validation_macro_f1=.64,accuracy=.9,evaluation_score=1),
          dict(run_id='fast',validation_macro_f1=.65,accuracy=.8,evaluation_score=1)]
    assert choose_run(runs)['run_id']=='control'
    runs[2]['validation_macro_f1']=.66
    assert choose_run(runs)['run_id']=='fast'


def test_refuse_existing_run_and_path_traversal(tmp_path):
    path=reserve_run_directory(tmp_path,'lr2e5')
    (path/'sentinel').write_text('keep')
    with pytest.raises(FileExistsError): reserve_run_directory(tmp_path,'lr2e5')
    with pytest.raises(ValueError): reserve_run_directory(tmp_path,'../outside')
    assert (path/'sentinel').read_text()=='keep'


def test_provenance_hashes_exact_bytes_including_windows_newlines(tmp_path):
    path,obj=fixture(tmp_path)
    path.write_bytes(json.dumps(obj,indent=2).replace('\n','\r\n').encode())
    _,_,provenance=load_tuning_splits(tmp_path)
    assert provenance['tuning_input_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()


def test_nll_preserves_small_true_class_probabilities_in_float32():
    import numpy as np
    from triage.tuning import probability_nll
    p=np.array([[1e-9,1-1e-9],[.5,.5]],dtype=np.float32)
    expected=-(np.log(1e-9)+np.log(.5))/2
    assert probability_nll(p,np.array([0,1]))==pytest.approx(expected,abs=1e-6)
