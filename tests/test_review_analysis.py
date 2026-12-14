"""Check derived counts independently of model weights and complaint text."""
import pytest

from demo.review_analysis import review_analysis
from demo.server import saved_study


@pytest.mark.parametrize('april', [False, True])
def test_frozen_review_counts_reconcile(april):
    study = saved_study(april)
    for model in study['models'].values():
        result = model['review_analysis']
        assert set(result['policies']) == {'0.5', '0.7', '0.9'}
        bins = model['probability']['bins']
        assert [b['lower'] for b in bins[-2:]] == pytest.approx([.8, .9])
        assert sum(b['n'] for b in bins) == study['n']
        assert sum(round(b['n'] * (1 - b['accuracy'])) for b in bins if b['n']) == result['total_errors']
        for target, row in result['policies'].items():
            policy = model['thresholds'][target]
            assert row['referred'] + policy['accepted'] == study['n']
            assert row['captured'] + policy['errors'] == result['total_errors']
            assert row['lift'] == pytest.approx(row['capture_rate'] / policy['review_rate'])
            for field in ('workload', 'errors'):
                assert sum(g[field] for g in row['category_shares'].values()) == pytest.approx(1)


def test_april_tapt_diagnostic_denominators():
    analysis = saved_study(True)['models']['tapt']['review_analysis']
    review = analysis['policies']['0.7']
    assert review['referred'] == 711
    assert review['capture_rate'] == pytest.approx(404 / 748)
    assert review['expected_random_errors'] == pytest.approx(711 * 748 / 2513)
    assert analysis['high_confidence'] == dict(n=1235, errors=146, risk=146 / 1235)
    group = review['category_shares']['Other features, terms, or problems']
    assert group == dict(workload=186 / 1802, errors=150 / 344)


def test_undefined_rates_are_not_zero():
    result = review_analysis(dict(
        n=1, accuracy=1, curve=[dict(accepted=1, errors=0)],
        probability=dict(bins=[dict(lower=.9, n=0, accuracy=None)]),
        thresholds={'0.5': dict(accepted=0, errors=0, per_category={'A': dict(accepted=0, errors=0)})}))
    row = result['policies']['0.5']
    assert result['high_confidence']['risk'] is None
    assert row['capture_rate'] is row['lift'] is None
    assert row['category_shares']['A'] == dict(workload=None, errors=None)
