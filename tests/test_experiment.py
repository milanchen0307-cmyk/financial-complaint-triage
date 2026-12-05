import json

import numpy as np
import pytest

from triage.experiment import load_frozen_splits, summarize_predictions


def fixture_data(tmp_path):
    (tmp_path/'data/interim').mkdir(parents=True)
    (tmp_path/'data/processed').mkdir(parents=True)
    rows = [dict(id=str(i),date=date,label=label,text='example') for i,date,label in
            [(1,'2024-08-01','b'),(2,'2024-09-01','a'),(3,'2024-12-01','a'),(4,'2024-12-20','b')]]
    (tmp_path/'data/interim/credit_card_candidates.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    splits = dict(train=['1','2'],validation=['3'],pilot_evaluation=['4'])
    path=tmp_path/'data/processed/pilot_splits.json'
    path.write_text(json.dumps(splits))
    return splits,path


def test_loader_preserves_ids_and_alphabetical_label_mapping(tmp_path):
    fixture_data(tmp_path)
    parts, labels, provenance = load_frozen_splits(tmp_path)
    assert labels == ['a','b']
    assert [r['id'] for r in parts['train']] == ['1','2']
    assert len(provenance['split_sha256']) == 64


@pytest.mark.parametrize('kind',['overlap','missing','chronology'])
def test_invalid_split_rejected(tmp_path,kind):
    splits,path=fixture_data(tmp_path)
    if kind=='overlap': splits['validation']=['1']
    elif kind=='missing': splits['validation']=['999']
    else: splits['train'],splits['pilot_evaluation']=splits['pilot_evaluation'],splits['train']
    path.write_text(json.dumps(splits))
    with pytest.raises(ValueError): load_frozen_splits(tmp_path)


def test_evaluation_uses_column_order_and_validation_thresholds():
    result=summarize_predictions(['a','b'],['a','b'],np.array([[.9,.1],[.4,.6]]),
                                 np.array([[.8,.2],[.7,.3]]))
    assert result['accuracy']==.5
    assert result['thresholds'][0]['threshold']==.9
    assert result['thresholds'][0]['accepted']==0
    assert result['thresholds'][0]['risk'] is None


def test_invalid_probability_rows_rejected():
    with pytest.raises(ValueError):
        summarize_predictions(['a','b'],['a'],np.array([[.9,.9]]),np.array([[.9,.1]]))
