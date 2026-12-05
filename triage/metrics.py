"""Threshold-based metrics. Threshold fitting never requires test labels."""

import math

import numpy as np


def _scores(confidence):
    values = np.asarray(confidence, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError('Confidence must be a nonempty one-dimensional array.')
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Confidence scores must be finite values in [0, 1].')
    return values


def _inputs(y_true, y_pred, confidence):
    scores = _scores(confidence)
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    if true.shape != scores.shape or pred.shape != scores.shape:
        raise ValueError('Labels, predictions and confidence must have equal lengths.')
    return true, pred, scores


def selective_metrics(y_true, y_pred, confidence, threshold):
    """Evaluate an already-selected threshold; None denotes undefined risk."""
    true, pred, scores = _inputs(y_true, y_pred, confidence)
    if not math.isfinite(threshold):
        raise ValueError('Threshold must be finite.')
    mask = scores >= threshold
    accepted = int(mask.sum())
    errors = int(((true != pred) & mask).sum())
    coverage = accepted / len(scores)
    return dict(threshold=float(threshold), accepted=accepted, errors=errors,
                coverage=coverage, review_rate=1 - coverage,
                risk=errors / accepted if accepted else None)


def threshold_for_coverage(confidence, coverage):
    """Choose a validation threshold attaining at least target coverage.

    All tied scores are accepted together, so achieved coverage can be larger.
    Freeze this value before evaluating a later test period.
    """
    scores = _scores(confidence)
    if not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('Target coverage must be in (0, 1].')
    k = math.ceil(coverage * len(scores))
    return float(np.sort(scores)[-k])


def risk_coverage_curve(y_true, y_pred, confidence):
    """Diagnostic curve at achievable thresholds, with ties grouped."""
    true, pred, scores = _inputs(y_true, y_pred, confidence)
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    cumulative_errors = np.cumsum((true != pred)[order])
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(scores) - 1]
    return [dict(threshold=float(ranked[i]), accepted=int(i + 1),
                 errors=int(cumulative_errors[i]), coverage=float((i + 1) / len(scores)),
                 review_rate=float(1 - (i + 1) / len(scores)),
                 risk=float(cumulative_errors[i] / (i + 1))) for i in ends]
