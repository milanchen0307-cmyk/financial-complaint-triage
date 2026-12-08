"""Chronological roles and partition-specific access; final test requires sealing."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from triage.experiment import save_json

PERIODS={'calibration':('2025-01-01','2025-01-15'),
         'threshold_selection':('2025-01-16','2025-01-31'),
         'final_test':('2025-02-01','2025-02-28')}


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def validate_partitions(parts,labels):
    if set(parts)!=set(PERIODS) or not labels or labels!=sorted(set(labels)):
        raise ValueError('Invalid partitions or alphabetical labels')
    seen=set()
    for name,(start,end) in PERIODS.items():
        rows=parts[name]
        if not rows: raise ValueError('Empty partition: '+name)
        for r in rows:
            if r['id'] in seen or not start<=r['date']<=end or r['label'] not in labels:
                raise ValueError('Duplicate ID, wrong period or unknown label')
            seen.add(r['id'])


def screen_rows(rows,labels,seen_hashes,conflicts,old_ids):
    seen=set(seen_hashes); ids=set(old_ids); kept=[]; counts=Counter()
    for r in sorted(rows,key=lambda r:(r['date'],r['id'])):
        if r['id'] in ids: raise ValueError('Repeated complaint ID')
        ids.add(r['id'])
        if r['text_hash'] in conflicts: counts['training_conflict']+=1
        elif r['text_hash'] in seen: counts['canonical_duplicate']+=1
        elif len(r['text'].split())<20: counts['under_20_words']+=1
        else:
            seen.add(r['text_hash'])
            if r['label'] not in labels: counts['outside_eight_labels']+=1
            else: kept.append(r)
    return kept,dict(counts)


def write_partitions(root,parts,labels,provenance):
    root=Path(root); validate_partitions(parts,labels)
    folder=root/'data/locked_evaluation'; folder.mkdir(parents=True,exist_ok=False)
    manifest=dict(schema_version=1,labels=labels,provenance=provenance,partitions={})
    for name,rows in parts.items():
        path=folder/f'{name}.json'; save_json(path,rows)
        manifest['partitions'][name]=dict(path=path.relative_to(root).as_posix(),sha256=sha256(path),
            n=len(rows),ids=[r['id'] for r in rows],date_min=min(r['date'] for r in rows),
            date_max=max(r['date'] for r in rows),class_counts=dict(Counter(r['label'] for r in rows)))
    save_json(root/'reports/locked_evaluation/partitions.json',manifest)
    return manifest
