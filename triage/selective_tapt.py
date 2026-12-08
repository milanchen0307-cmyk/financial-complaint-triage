"""Validation-only admission, selective metrics and prespecified selectors."""
import math
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from triage.locked_triage import equal_coverage_risk
from triage.tuning import load_tuning_splits, probability_nll


def load_inputs(root, smoke=False):
    parts, labels, provenance = load_tuning_splits(root)
    windows = {'train': ('2024-08-01', '2024-11-30'),
               'validation': ('2024-12-01', '2024-12-15')}
    for name, rows in parts.items():
        lo, hi = windows[name]
        if any(not lo <= r['date'] <= hi for r in rows):
            raise ValueError('Input outside original training/validation window')
    if not smoke and (len(parts['train']), len(parts['validation']), len(labels)) != (8963,1179,8):
        raise ValueError('Unexpected full-run partition sizes')
    return parts, labels, provenance


def selection_metrics(probabilities, targets):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(targets)
    if (p.ndim != 2 or not len(p) or p.shape[1] < 2 or y.shape != (len(p),)
        or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
        or not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y >= p.shape[1]).any()):
        raise ValueError('Invalid probabilities or targets')
    risks = {str(c):equal_coverage_risk(y,p,c) for c in (.5,.7,.9)}
    return dict(validation_macro_f1=float(f1_score(y,p.argmax(1),labels=np.arange(p.shape[1]),average='macro',zero_division=0)),
                validation_accuracy=float(accuracy_score(y,p.argmax(1))),
                validation_nll=probability_nll(p,y), equal_coverage_risk=risks,
                selective_score=float(np.mean(list(risks.values()))))


def select_epochs(history):
    if (not history or len({r['epoch'] for r in history}) != len(history)
        or any(not math.isfinite(r[k]) for r in history for k in ('validation_macro_f1','selective_score'))):
        raise ValueError('Invalid epoch history')
    best = min(history,key=lambda r:(-r['validation_macro_f1'],r['epoch']))
    eligible = [r for r in history if r['validation_macro_f1'] >= best['validation_macro_f1']-.0100-1e-12]
    selective = min(eligible,key=lambda r:(r['selective_score'],-r['validation_macro_f1'],r['epoch']))
    return {'macro_f1':best['epoch'],'selective':selective['epoch']}
