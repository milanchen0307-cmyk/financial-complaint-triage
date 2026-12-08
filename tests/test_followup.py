import json
import numpy as np
import pytest
from triage.experiment import save_json
from triage.locked_data import sha256
import triage.followup as f


def parts():
    return {name:[dict(id=name,date=dates[0],label='a',text='example')]
            for name,dates in f.PERIODS.items()}


def test_new_periods_and_disjoint_ids():
    p=parts(); f.validate_parts(p,['a','b'])
    p['final_test'][0]['date']='2025-02-01'
    with pytest.raises(ValueError): f.validate_parts(p,['a','b'])
    p=parts(); p['final_test'][0]['id']='calibration'
    with pytest.raises(ValueError): f.validate_parts(p,['a','b'])


def test_final_data_cannot_be_loaded_without_committed_freeze(tmp_path):
    with pytest.raises(PermissionError): f.load_part(tmp_path,'final_test')


def test_gate_rejects_missing_or_changed_bound_files(tmp_path,monkeypatch):
    save_json(tmp_path/'weights.json',{'value':1})
    monkeypatch.setattr(f,'bound_paths',lambda root:['weights.json'])
    obj=dict(schema_version=2,models=f.MODELS,files={'weights.json':sha256(tmp_path/'weights.json')})
    save_json(tmp_path/f.FREEZE,obj)
    monkeypatch.setattr(f,'_git',lambda *a:json.dumps(obj).encode())
    assert f.verify_freeze(tmp_path)==obj
    save_json(tmp_path/'weights.json',{'value':2})
    with pytest.raises(ValueError): f.verify_freeze(tmp_path)


def test_gate_rejects_uncommitted_and_incomplete_manifest(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'bound_paths',lambda root:['missing'])
    save_json(tmp_path/f.FREEZE,dict(schema_version=2,models=f.MODELS,files={}))
    with pytest.raises(ValueError): f.verify_freeze(tmp_path)
    monkeypatch.setattr(f,'bound_paths',lambda root:[])
    obj=dict(schema_version=2,models=f.MODELS,files={})
    save_json(tmp_path/f.FREEZE,obj)
    monkeypatch.setattr(f,'_git',lambda *a:b'{}')
    with pytest.raises(PermissionError): f.verify_freeze(tmp_path)


def test_calibration_entry_point_rejects_sealed_run(tmp_path):
    save_json(tmp_path/f.FREEZE,{})
    with pytest.raises(PermissionError): f.require_unsealed(tmp_path)


def test_partition_loader_rejects_replaced_ids_and_wrong_path(tmp_path):
    f.write_parts(tmp_path,parts(),['a','b'],{})
    rows,labels,_=f.load_part(tmp_path,'calibration')
    assert rows[0]['id']=='calibration'
    meta=json.loads((tmp_path/f.PARTITIONS).read_text())
    meta['partitions']['calibration']['path']='../outside.json'
    save_json(tmp_path/f.PARTITIONS,meta)
    with pytest.raises(ValueError): f.load_part(tmp_path,'calibration')


def test_prediction_cache_rejects_wrong_freeze(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'load_part',lambda *args:([{'id':'1','label':'a'}],['a','b'],{}))
    save_json(tmp_path/f.FREEZE,{})
    a,b=f.prediction_paths(tmp_path,'tfidf','final_test')
    save_json(b,{'freeze_sha256':'wrong'})
    with pytest.raises(ValueError,match='freeze'): f.read_predictions(tmp_path,'tfidf','final_test')


def test_primary_bootstrap_averages_each_draw_before_interval():
    from triage.followup_stats import paired_summary
    y=np.array([0,1,0,1]); perfect=np.array([[.9,.1],[.1,.9]]*2); wrong=perfect[:,::-1]
    thresholds={str(x):.5 for x in [.5,.7,.9]}
    result=paired_summary(y,wrong,perfect,thresholds,thresholds,reps=20)
    mean=result['mean_equal_coverage_risk_delta']
    assert mean['estimate']==pytest.approx(1.)
    assert mean['ci95']==[1.,1.] and mean['ci97_5']==[1.,1.]
    assert result['macro_f1_delta']['estimate']==pytest.approx(-1.)
    assert result['model_a']['per_coverage']['0.7']['equal_coverage_risk']['ci95']==[1.,1.]
    assert result['model_b']['per_coverage']['0.7']['equal_coverage_risk']['ci95']==[0.,0.]


def test_primary_bootstrap_handles_ties_and_empty_acceptance():
    from triage.followup_stats import paired_summary
    y=np.array([0,1]*4); p=np.full((8,2),.5)
    thresholds={str(x):.9 for x in [.5,.7,.9]}
    r=paired_summary(y,p,p,thresholds,thresholds,reps=20)
    assert r['mean_equal_coverage_risk_delta']['ci95']==[0.,0.]
    assert r['per_coverage']['0.7']['fixed_threshold_risk_delta']['valid_draws']==0


def test_historical_archive_and_transitive_protection_reject_changes(tmp_path):
    from triage.followup_prepare import verify_historical_archive
    archive=tmp_path/'data/raw/CCDB_Export_9_January_2025_through_February_2025.zip'
    archive.parent.mkdir(parents=True); archive.write_bytes(b'original')
    save_json(tmp_path/'reports/CCDB_Export_9_January_2025_through_February_2025.manifest.json',{'sha256':sha256(archive)})
    assert verify_historical_archive(tmp_path)==archive
    archive.write_bytes(b'changed')
    with pytest.raises(ValueError): verify_historical_archive(tmp_path)


def test_inference_manifest_rejects_tokenizer_or_code_change(tmp_path,monkeypatch):
    bound=tmp_path/'tokenizer.json'; bound.write_text('original')
    monkeypatch.setattr(f,'inference_payload',lambda root:{'files':{'tokenizer.json':sha256(bound)},'spec':{'length':384}})
    f.pin_inference(tmp_path)
    bound.write_text('changed')
    with pytest.raises(ValueError): f.verify_inference(tmp_path)


def test_prediction_cache_must_bind_inference_manifest(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'load_part',lambda *args:([{'id':'1','label':'a'}],['a','b'],{}))
    monkeypatch.setattr(f,'verify_inference',lambda root:'current')
    _,meta=f.prediction_paths(tmp_path,'tfidf','calibration')
    save_json(meta,{'inference_manifest_sha256':'stale'})
    with pytest.raises(ValueError,match='inference'): f.read_predictions(tmp_path,'tfidf','calibration')


def test_report_cannot_bypass_freeze(tmp_path):
    from triage.followup_report import render
    with pytest.raises(PermissionError): render(tmp_path)
