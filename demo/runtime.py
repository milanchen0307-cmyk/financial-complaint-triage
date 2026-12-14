"""Inference only: exact saved weights, temperatures and acceptance cutoffs."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from triage.calibration import calibrated_probabilities

MODEL_KEYS = ('tfidf_full', 'bilstm', 'transformer_tuned')
RESEARCH_KEYS = ('tfidf', 'transformer', 'tapt')
TARGETS = ('0.5', '0.7', '0.9')
TOKENIZER_FILES = tuple('models/distilbert-base-uncased/'+n for n in
                        ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_manifest(root):
    root = Path(root).resolve()
    obj = json.loads((root/'artifacts/frozen_manifest.json').read_text(encoding='utf-8'))
    if (obj.get('schema_version') != 1 or set(obj['models']) != set(MODEL_KEYS)
            or obj['targets'] != list(TARGETS) or len(obj['labels']) != 8
            or len(set(obj['labels'])) != 8):
        raise ValueError('Invalid frozen manifest')
    for rel in obj['files']:
        if not (root/rel).resolve().is_relative_to(root):
            raise ValueError('Asset path escapes the project')
    for key, entry in obj['models'].items():
        if entry['path'] not in obj['files'] or not (root/entry['path']).resolve().is_relative_to(root):
            raise ValueError('Unverified model path')
        if not np.isfinite(entry['temperature']) or not .05 <= entry['temperature'] <= 20:
            raise ValueError('Invalid temperature')
        if set(entry['thresholds']) != set(TARGETS) or any(
                not np.isfinite(t) or not 0 <= t <= 1 for t in entry['thresholds'].values()):
            raise ValueError('Invalid acceptance threshold')
        if entry['max_length'] != (None if key == 'tfidf_full' else 384):
            raise ValueError('Only the frozen input lengths are supported')
    return obj


def research_manifest(root, original):
    """Bind the three April classifiers to the published March policies."""
    hashes = json.loads((root/'artifacts/research_provenance.json').read_text())['published_evidence_sha256']

    def evidence(name):
        rel = 'results/april/' + name
        if digest(root/rel) != hashes[rel]:
            raise ValueError('April research manifest checksum mismatch')
        return json.loads((root/rel).read_text(encoding='utf-8'))

    policies = evidence('policies.json')['models']
    pinned = evidence('model_manifest.json')
    inference = evidence('inference_manifest.json')
    files = dict(pinned['files'])
    for path in TOKENIZER_FILES:
        if inference['files'][path] != original['files'][path]:
            raise ValueError('Incompatible tokenizer assets')
        files[path] = original['files'][path]
    entries = {}
    for key, base in [('tfidf', 'tfidf_full'), ('transformer', 'transformer_tuned'), ('tapt', None)]:
        path = pinned['models'][key]
        if base:
            entry = original['models'][base]
            if entry['path'] != path or original['files'][path] != files[path]:
                raise ValueError('April comparator weights differ from the original release')
        else:
            entry = dict(title='TAPT DistilBERT', path=path, selected_epoch=4, max_length=384)
        entries[key] = {**entry, **policies[key]['variants']['calibrated']}
    return dict(models=entries, labels=original['labels'], files=files, targets=original['targets'])


def verify_assets(root, manifest, files):
    root = Path(root).resolve()
    for rel in files:
        path = (root/rel).resolve()
        if not path.is_relative_to(root) or rel not in manifest['files']:
            raise ValueError('Unverified asset path')
        if not path.is_file():
            raise FileNotFoundError('Model assets are missing. Run python scripts/install_assets.py PATH_TO_MODEL_BUNDLE.')
        if digest(path) != manifest['files'][rel]:
            raise ValueError('Model asset checksum mismatch. Restore the supplied model bundle.')


def validate_request(payload, *, models=MODEL_KEYS):
    if not isinstance(payload, dict) or set(payload) != {'text', 'model', 'target'}:
        raise ValueError('Provide only text, model and a frozen coverage target.')
    if payload['model'] not in models or payload['target'] not in TARGETS:
        raise ValueError('Choose a listed model and a 50%, 70% or 90% target.')
    text = payload['text']
    if not isinstance(text, str) or not 20 <= len(text.strip()) <= 20000:
        raise ValueError('Enter an English complaint between 20 and 20,000 characters.')
    return dict(payload, text=text.strip())


def route_scores(scores, manifest, model, target):
    if model not in manifest['models'] or target not in TARGETS:
        raise ValueError('Unknown frozen policy')
    scores = np.asarray(scores, dtype=float)
    labels = manifest['labels']
    if scores.shape != (len(labels),) or not np.isfinite(scores).all():
        raise ValueError('Invalid model scores')
    policy = manifest['models'][model]
    p = calibrated_probabilities(scores[None, :], policy['temperature'])[0]
    index = int(np.argmax(p))
    confidence, threshold = float(p[index]), policy['thresholds'][target]
    return dict(model=model, model_title=policy['title'], category=labels[index],
                confidence=confidence, threshold=threshold, target=float(target),
                accepted=confidence >= threshold,
                decision='Automatic classification' if confidence >= threshold else 'Human review suggested',
                probabilities=[dict(label=labels[i], probability=float(p[i]))
                               for i in np.argsort(-p, kind='stable')])


class Runtime:
    def __init__(self, root, device=None):
        self.root = Path(root).resolve()
        self.manifest = load_manifest(self.root)
        self.device = device
        self.loaded = {}
        self.tokenizer = None
        self.lock = threading.Lock()

    def availability(self, manifest=None):
        manifest = manifest or self.manifest
        return {k: all((self.root/p).is_file() for p in
                       [v['path']]+([] if v['max_length'] is None else list(TOKENIZER_FILES)))
                for k, v in manifest['models'].items()}

    def _load(self, key, manifest):
        entry = manifest['models'][key]
        # Reuse identical weights across studies, never their calibration settings.
        path = entry['path']
        if path in self.loaded:
            return self.loaded[path]
        if key == 'tapt' and not (self.root/path).is_file():
            raise FileNotFoundError('Install the optional research bundle with scripts/install_assets.py --tapt.')
        needed = [path]+([] if entry['max_length'] is None else list(TOKENIZER_FILES))
        verify_assets(self.root, manifest, needed)
        if entry['max_length'] is None:
            import joblib
            model = joblib.load(self.root/entry['path'])
            if model['classifier'].classes_.tolist() != self.manifest['labels']:
                raise ValueError('Model label order differs from the frozen policy')
        else:
            import torch
            from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
            from triage.neural import BiLSTMClassifier
            torch.set_num_threads(4)
            if self.device is None:
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            directory = self.root/'models/distilbert-base-uncased'
            if self.tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            state = torch.load(self.root/entry['path'], map_location='cpu', weights_only=True)
            labels = self.manifest['labels']
            if state['config']['labels'] != labels or state['epoch'] != entry['selected_epoch']:
                raise ValueError('Wrong checkpoint version')
            if key == 'bilstm':
                model = BiLSTMClassifier(len(self.tokenizer), len(labels))
            else:
                config = AutoConfig.from_pretrained(directory, local_files_only=True)
                config.num_labels = len(labels)
                config.id2label = dict(enumerate(labels))
                config.label2id = {s:i for i,s in enumerate(labels)}
                model = AutoModelForSequenceClassification.from_config(config)
            model.load_state_dict(state['state_dict'], strict=True)
            model = model.to(self.device).eval()
        self.loaded[path] = model
        return model

    def predict(self, payload):
        return self._predict(validate_request(payload), self.manifest)

    def predict_research(self, payload):
        request = validate_request(payload, models=RESEARCH_KEYS)
        manifest = research_manifest(self.root, self.manifest)
        return dict(self._predict(request, manifest), study='april', policy_month='March 2025')

    def _predict(self, request, manifest):
        with self.lock:
            key, text = request['model'], request['text']
            model = self._load(key, manifest)
            full_length = None
            if manifest['models'][key]['max_length'] is None:
                scores = model['classifier'].decision_function(model['vectorizer'].transform([text]))[0]
            else:
                import torch
                full_length = len(self.tokenizer(text, truncation=False, verbose=False)['input_ids'])
                enc = self.tokenizer([text], max_length=384, padding='max_length',
                                     truncation=True, return_tensors='pt')
                with torch.no_grad():
                    out = model(input_ids=enc['input_ids'].to(self.device),
                                attention_mask=enc['attention_mask'].to(self.device))
                    if not isinstance(out, torch.Tensor): out = out.logits
                    scores = out.float().cpu().numpy()[0]
            result = route_scores(scores, manifest, key, request['target'])
            result.update(tokens=full_length, truncated=full_length is not None and full_length > 384)
            return result
