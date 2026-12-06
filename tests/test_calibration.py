import numpy as np
import pytest
from scipy.special import softmax
from triage.calibration import calibrated_probabilities,fit_temperature,probability_metrics


def test_temperature_identity_argmax_and_extreme_stability():
    x=np.array([[1000.,999.,-1000.],[-500.,-499.,-501.]])
    np.testing.assert_allclose(calibrated_probabilities(x,1),softmax(x,axis=1))
    for t in [.05,2,20]:
        p=calibrated_probabilities(x,t)
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1),1)
        assert np.array_equal(p.argmax(1),x.argmax(1))


def test_overconfident_example_improves_nll():
    x=np.tile([[8.,0.]],[10,1]); y=np.array([0]*7+[1]*3)
    fit=fit_temperature(x,y)
    assert fit['success'] and fit['temperature']>1
    assert fit['nll_after']<fit['nll_before']


def test_invalid_temperature_and_scores():
    for t in [0,-1,np.nan,np.inf]:
        with pytest.raises(ValueError): calibrated_probabilities([[1.,2.]],t)
    with pytest.raises(ValueError): fit_temperature([[np.nan,1]],[0])
    with pytest.raises(ValueError): fit_temperature([[1.,2.]],[2])


def test_reliability_bins_include_one_and_brier_convention():
    m=probability_metrics(np.array([[1.,0.],[.5,.5]]),np.array([0,1]))
    assert sum(b['n'] for b in m['bins'])==2
    assert m['bins'][-1]['n']==1
    assert m['brier']==pytest.approx(.25)
    assert m['ece']==pytest.approx(.25)


def test_reporting_nll_uses_log_scores_without_underflow_cap():
    x=np.array([[1000.,-1000.]])
    m=probability_metrics(calibrated_probabilities(x),np.array([1]),scores=x,temperature=1.)
    assert m['nll']==pytest.approx(2000.)
