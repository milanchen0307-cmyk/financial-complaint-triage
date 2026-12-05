"""Frozen development partitions and common model evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from triage.metrics import selective_metrics, threshold_for_coverage


def load_frozen_splits(root):
    root = Path(root)
    path = root / 'data/processed/pilot_splits.json'
    source = root / 'data/interim/credit_card_candidates.jsonl'
    splits = json.loads(path.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    lookup = {r['id']: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate source IDs')
    names = ['train', 'validation', 'pilot_evaluation']
    ids = [i for name in names for i in splits[name]]
    if len(ids) != len(set(ids)) or any(i not in lookup for i in ids):
        raise ValueError('Overlapping, duplicate or missing split IDs')
    parts = {name: [lookup[i] for i in splits[name]] for name in names}
    if any(not part for part in parts.values()):
        raise ValueError('Empty partition')
    for earlier, later in zip(names, names[1:]):
        if max(r['date'] for r in parts[earlier]) >= min(r['date'] for r in parts[later]):
            raise ValueError('Partitions must follow strict chronological order')
    labels = sorted({r['label'] for r in parts['train']})
    if any(r['label'] not in labels for part in parts.values() for r in part):
        raise ValueError('Unseen evaluation label')
    return parts, labels, dict(split_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def summarize_predictions(labels, true, val_probabilities, probabilities):
    labels = np.asarray(labels)
    true = np.asarray(true)
    val, prob = (np.asarray(p) for p in (val_probabilities, probabilities))
    for p in (val, prob):
        if (p.ndim != 2 or not len(p) or p.shape[1] != len(labels)
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1, atol=1e-5)):
            raise ValueError('Invalid probability matrix')
    if len(true) != len(prob) or not np.isin(true, labels).all():
        raise ValueError('Invalid truth labels')
    pred, confidence = labels[prob.argmax(axis=1)], prob.max(axis=1)
    result = dict(accuracy=float(accuracy_score(true, pred)),
                  macro_f1=float(f1_score(true, pred, labels=labels, average='macro', zero_division=0)),
                  classification_report=classification_report(true, pred, labels=labels, output_dict=True, zero_division=0),
                  thresholds=[])
    for coverage in [.5, .7, .9]:
        threshold = threshold_for_coverage(val.max(axis=1), coverage)
        point = selective_metrics(true, pred, confidence, threshold)
        point['validation_target_coverage'] = coverage
        point['per_category'] = {str(label): selective_metrics(true[true == label], pred[true == label],
            confidence[true == label], threshold) for label in labels if np.any(true == label)}
        result['thresholds'].append(point)
    return result


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
