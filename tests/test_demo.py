import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from demo.runtime import load_manifest, route_scores, validate_request, verify_assets


def manifest_fixture(tmp_path):
    source = Path(__file__).resolve().parents[1]/'artifacts/frozen_manifest.json'
    obj = json.loads(source.read_text())
    p = tmp_path/'artifacts/frozen_manifest.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(obj))
    return p, obj


def test_frozen_cutoff_accepts_exact_tie_and_rejects_lower_confidence(tmp_path):
    _, obj = manifest_fixture(tmp_path)
    # Eight equal logits have exactly 1/8 calibrated probability for every class.
    confidence = route_scores(np.zeros(8), obj, 'transformer_tuned', '0.7')['confidence']
    obj['models']['transformer_tuned']['thresholds']['0.7'] = confidence
    tied = route_scores(np.zeros(8), obj, 'transformer_tuned', '0.7')
    assert tied['decision'] == 'Automatic classification'
    assert tied['confidence'] == pytest.approx(.125)
    obj['models']['transformer_tuned']['thresholds']['0.7'] = np.nextafter(confidence, 1.)
    assert route_scores(np.zeros(8), obj, 'transformer_tuned', '0.7')['decision'] == 'Human review suggested'


def test_temperature_changes_probabilities_without_relabeling(tmp_path):
    _, obj = manifest_fixture(tmp_path)
    scores = np.array([3., 1., 0., -.5, -1., -2., -3., -4.])
    out = route_scores(scores, obj, 'transformer_tuned', '0.5')
    expected = np.exp(scores/obj['models']['transformer_tuned']['temperature'])
    expected /= expected.sum()
    assert out['category'] == obj['labels'][0]
    assert out['confidence'] == pytest.approx(expected[0])
    assert out['threshold'] == obj['models']['transformer_tuned']['thresholds']['0.5']
    assert sum(x['probability'] for x in out['probabilities']) == pytest.approx(1.)


@pytest.mark.parametrize('change', ['path', 'temperature', 'threshold', 'model'])
def test_manifest_rejects_invalid_or_unfrozen_policies(tmp_path, change):
    p, obj = manifest_fixture(tmp_path)
    if change == 'path': obj['models']['bilstm']['path'] = '../outside.pt'
    if change == 'temperature': obj['models']['bilstm']['temperature'] = float('nan')
    if change == 'threshold': obj['models']['bilstm']['thresholds']['0.7'] = -1
    if change == 'model': obj['models']['transformer_512'] = copy.deepcopy(obj['models']['bilstm'])
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError): load_manifest(tmp_path)


def test_assets_are_checked_before_deserialization(tmp_path):
    p = tmp_path/'weights.pt'
    p.write_bytes(b'original')
    obj = dict(files={'weights.pt':hashlib.sha256(b'original').hexdigest()})
    verify_assets(tmp_path, obj, ['weights.pt'])
    p.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        verify_assets(tmp_path, obj, ['weights.pt'])


def test_request_cannot_supply_custom_threshold_or_512_model():
    good = dict(text='My credit card account was closed without an explanation.', model='bilstm', target='0.7')
    assert validate_request(good) == good
    for changed in [dict(good, threshold=.01), dict(good, model='transformer_512'),
                    dict(good, target='0.6'), dict(good, text=' '), dict(good, text='x'*20001)]:
        with pytest.raises(ValueError): validate_request(changed)
