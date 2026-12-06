"""Validation-only experiment boundaries and deterministic selection."""
import hashlib
import json
from pathlib import Path
import re
import math


def probability_nll(probabilities, targets):
    """Match the training runner's explicit 1e-12 probability floor."""
    import numpy as np
    p=np.asarray(probabilities)
    y=np.asarray(targets)
    return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())


def load_tuning_splits(root):
    path=Path(root)/'data/processed/tuning_train_validation.json'
    payload=path.read_text(encoding='utf-8')
    data=json.loads(payload)
    if set(data)!={'train','validation','labels','provenance'}:
        raise ValueError('Only training and validation input are permitted')
    parts={name:data[name] for name in ['train','validation']}
    if any(not rows for rows in parts.values()): raise ValueError('Empty partition')
    ids=[r['id'] for rows in parts.values() for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('Overlapping or duplicate IDs')
    if max(r['date'] for r in parts['train'])>=min(r['date'] for r in parts['validation']):
        raise ValueError('Chronological split violated')
    labels=sorted({r['label'] for r in parts['train']})
    if labels!=data['labels'] or any(r['label'] not in labels for r in parts['validation']):
        raise ValueError('Invalid label mapping')
    provenance=dict(data['provenance'],tuning_input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return parts,labels,provenance


def choose_run(runs):
    if not runs or any(not math.isfinite(r['validation_macro_f1']) for r in runs):
        raise ValueError('No valid validation scores')
    return max(runs,key=lambda r:r['validation_macro_f1'])


def reserve_run_directory(root,run_id):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',run_id): raise ValueError('Unsafe run ID')
    path=Path(root)/'models/validation_sweep'/run_id
    path.mkdir(parents=True,exist_ok=False)
    return path
