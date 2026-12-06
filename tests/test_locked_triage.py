import numpy as np
import pytest
from triage.locked_triage import equal_coverage_risk,evaluate_variant,paired_risk_bootstrap
from triage.metrics import threshold_for_coverage
from triage.locked_triage import aggregate_for_report


def test_equal_coverage_uses_expected_error_inside_ties():
    # One correct score .9, then a tie with one error and one correct.
    y=np.array([0,0,1]); p=np.array([[.9,.1],[.7,.3],[.7,.3]])
    assert equal_coverage_risk(y,p,2/3)==pytest.approx(.25)
    assert equal_coverage_risk(y,p,1)==pytest.approx(1/3)


def test_fixed_threshold_is_not_refitted_to_test_and_absent_category():
    selection=np.array([.99,.95,.9,.8])
    threshold=threshold_for_coverage(selection,.5)
    p=np.array([[.7,.2,.1],[.6,.3,.1]])
    rows=[{'id':'a','label':'a'},{'id':'b','label':'b'}]
    m=evaluate_variant(['a','b','c'],rows,p,{'0.5':threshold})
    assert m['thresholds']['0.5']['coverage']==0
    assert m['thresholds']['0.5']['risk'] is None
    assert m['thresholds']['0.5']['per_category']['c']['coverage'] is None
    assert m['random_referral_expected_risk']==.5


def test_whole_tie_threshold_and_bootstrap_identity():
    p=np.array([[.8,.2],[.8,.2],[.4,.6],[.4,.6]])
    y=np.array([0,1,1,0]); thresholds={'0.5':.8}
    rows=[dict(id=str(i),label=['a','b'][v]) for i,v in enumerate(y)]
    m=evaluate_variant(['a','b'],rows,p,thresholds)
    assert m['thresholds']['0.5']['accepted']==2
    result=paired_risk_bootstrap(y,p,p,thresholds,thresholds,reps=30)
    assert result['0.5']['equal_coverage_risk_delta']['ci95']==[0.,0.]
    assert result['0.5']['fixed_threshold_risk_delta']['ci95']==[0.,0.]


def test_tracked_report_omits_record_predictions():
    p=np.array([[.8,.2],[.8,.2]])
    rows=[dict(id='secret1',label='a'),dict(id='secret2',label='b')]
    result=evaluate_variant(['a','b'],rows,p,{'0.5':.8})
    clean,examples=aggregate_for_report(result)
    import json
    assert 'secret2' not in json.dumps(clean)
    assert examples[0]['id']=='secret2'
    assert clean['error_category_pairs']==[{'recorded_label':'b','predicted_label':'a','n':1}]
