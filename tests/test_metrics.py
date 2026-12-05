import math

import pytest

from triage.metrics import risk_coverage_curve, selective_metrics, threshold_for_coverage


def test_known_review_tradeoff():
    result = selective_metrics([0, 1, 0, 1], [0, 0, 0, 0], [.9, .8, .7, .2], .7)
    assert result['coverage'] == .75
    assert result['review_rate'] == .25
    assert result['accepted'] == 3
    assert result['errors'] == 1
    assert result['risk'] == pytest.approx(1 / 3)


def test_no_acceptance_has_undefined_risk():
    result = selective_metrics([0], [0], [.2], .8)
    assert result['accepted'] == 0
    assert result['risk'] is None


def test_ties_cannot_be_split_to_improve_curve():
    curve = risk_coverage_curve([0, 1, 0], [0, 0, 0], [.8, .8, .2])
    assert [point['coverage'] for point in curve] == [pytest.approx(2 / 3), 1]
    assert curve[0]['risk'] == .5


def test_threshold_selected_on_validation_transfers_without_retargeting():
    threshold = threshold_for_coverage([.9, .8, .7, .6], .5)
    assert threshold == .8
    result = selective_metrics([0, 0], [0, 0], [.95, .9], threshold)
    assert result['coverage'] == 1


@pytest.mark.parametrize('scores', [[], [math.nan], [math.inf], [-.1], [1.1]])
def test_invalid_confidence_rejected(scores):
    with pytest.raises(ValueError):
        threshold_for_coverage(scores, .7)


@pytest.mark.parametrize('coverage', [0, -.1, 1.1, math.nan])
def test_invalid_coverage_rejected(coverage):
    with pytest.raises(ValueError):
        threshold_for_coverage([.5], coverage)


def test_mismatched_arrays_rejected():
    with pytest.raises(ValueError):
        selective_metrics([0], [0, 1], [.5], .5)


def test_nonfinite_threshold_rejected():
    with pytest.raises(ValueError):
        selective_metrics([0], [0], [.5], math.nan)
