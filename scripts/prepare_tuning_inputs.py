"""Export only training and validation records for the bounded LR comparison."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from triage.experiment import save_json
from triage.tuning import load_tuning_splits


def main():
    output = ROOT/'data/processed/tuning_train_validation.json'
    if output.exists(): raise FileExistsError('Tuning inputs already exist')
    split_path = ROOT/'data/processed/pilot_splits.json'
    source = ROOT/'data/interim/credit_card_candidates.jsonl'
    split = json.loads(split_path.read_text(encoding='utf-8'))
    selected = {k:split[k] for k in ('train', 'validation')}
    wanted = {i for values in selected.values() for i in values}
    if len(wanted) != sum(map(len, selected.values())):
        raise ValueError('Duplicate or overlapping IDs')
    lookup = {}
    with source.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in wanted:
                if row['id'] in lookup: raise ValueError('Duplicate selected source ID')
                lookup[row['id']] = row
    parts = {k:[lookup[i] for i in values] for k,values in selected.items()}
    labels = sorted({r['label'] for r in parts['train']})
    provenance = dict(original_split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
                      original_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      input_scope='train and validation only; no evaluation rows')
    save_json(output, dict(labels=labels, **parts, provenance=provenance))
    load_tuning_splits(ROOT)
    print('Training and validation inputs exported.')


if __name__ == '__main__': main()
