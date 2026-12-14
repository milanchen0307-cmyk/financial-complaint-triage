"""Descriptive diagnostics from frozen, calibrated aggregate counts only."""


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def review_analysis(model):
    """Summarize referral yield and residual errors without reading test rows."""
    n = model['n']
    full = model['curve'][-1]
    if full['accepted'] != n or full['errors'] != round(n * (1 - model['accuracy'])):
        raise ValueError('Full-coverage counts disagree with aggregate accuracy')
    errors = full['errors']
    # The saved ten-bin calibration histogram includes 1.0 in its last bin.
    bins = [b for b in model['probability']['bins'] if b['lower'] >= 0.8 and b['n']]
    confident = sum(b['n'] for b in bins)
    mistakes = sum(b['n'] - round(b['accuracy'] * b['n']) for b in bins)
    policies = {}
    for target, policy in model['thresholds'].items():
        referred = n - policy['accepted']
        captured = errors - policy['errors']
        expected = errors * referred / n
        shares = {
            label: dict(workload=fraction(group['accepted'], policy['accepted']),
                        errors=fraction(group['errors'], policy['errors']))
            for label, group in policy['per_category'].items()
        }
        policies[target] = dict(
            referred=referred, captured=captured, capture_rate=fraction(captured, errors),
            expected_random_errors=expected, lift=fraction(captured, expected),
            category_shares=shares)
    return dict(total_errors=errors, policies=policies,
                high_confidence=dict(n=confident, errors=mistakes,
                                     risk=fraction(mistakes, confident)))
