"""Separate March/April evaluation with immutable models and a committed gate."""
import json
from pathlib import Path
import numpy as np
from triage.experiment import save_json
from triage.locked_data import sha256
from triage.locked_inference import _git,validate_bindings

DATA='data/followup_evaluation'
REPORT='reports/followup_evaluation'
PARTITIONS=DATA+'/partitions_manifest.json'
FREEZE=REPORT+'/freeze.json'
PROTOCOL='docs/FOLLOWUP_EVALUATION_PROTOCOL.md'
PERIODS={'calibration':('2025-03-01','2025-03-15'),
         'threshold_selection':('2025-03-16','2025-03-31'),
         'final_test':('2025-04-01','2025-04-30')}
MODELS={'tfidf':'models/tfidf_full.joblib',
        'transformer':'models/validation_sweep/lr2e-5/best.pt',
        'tapt':'models/selective_tapt/full/tapt/epoch_4.pt'}
TARGETS=[.5,.7,.9]
INFERENCE=REPORT+'/inference_manifest.json'


def inference_payload(root):
    from importlib.metadata import version
    root=Path(root)
    paths={'triage/followup.py',REPORT+'/model_manifest.json'}
    paths|={p.relative_to(root).as_posix() for p in (root/'models/distilbert-base-uncased').glob('*') if p.is_file()}
    return dict(files={p:sha256(root/p) for p in sorted(paths)},
        spec=dict(models=MODELS,max_length=384,batch_size=8,precision='fp32',mode='eval',tfidf='saved full-text estimator'),
        versions={p:version(p) for p in ['torch','transformers','numpy','scipy','scikit-learn','joblib']})


def pin_inference(root):
    root=Path(root); require_unsealed(root)
    path=root/INFERENCE
    if path.exists(): return verify_inference(root)
    save_json(path,inference_payload(root))
    return sha256(path)


def verify_inference(root):
    root=Path(root); path=root/INFERENCE
    if not path.exists(): raise ValueError('Missing inference manifest')
    obj=json.loads(path.read_text()); validate_bindings(root,obj)
    if obj!=inference_payload(root): raise ValueError('Changed inference specification')
    return sha256(path)


def require_unsealed(root):
    if (Path(root)/FREEZE).exists(): raise PermissionError('Experiment is sealed; fitting is forbidden')


def validate_parts(parts,labels):
    if set(parts)!=set(PERIODS) or not labels or labels!=sorted(set(labels)):
        raise ValueError('Invalid partitions or labels')
    seen=set()
    for name,(start,end) in PERIODS.items():
        if not parts[name]: raise ValueError('Empty partition: '+name)
        for r in parts[name]:
            if r['id'] in seen or not start<=r['date']<=end or r['label'] not in labels:
                raise ValueError('Invalid dates, duplicate ID or label')
            seen.add(r['id'])


def write_parts(root,parts,labels,provenance):
    from collections import Counter
    root=Path(root); require_unsealed(root); validate_parts(parts,labels)
    if (root/PARTITIONS).exists(): raise FileExistsError('Partitions already prepared')
    (root/DATA/'partitions').mkdir(parents=True,exist_ok=False)
    obj=dict(labels=labels,provenance=provenance,partitions={})
    for name,rows in parts.items():
        path=root/DATA/'partitions'/f'{name}.json'; save_json(path,rows)
        obj['partitions'][name]=dict(path=path.relative_to(root).as_posix(),sha256=sha256(path),n=len(rows),
            ids=[r['id'] for r in rows],class_counts=dict(Counter(r['label'] for r in rows)),
            date_min=min(r['date'] for r in rows),date_max=max(r['date'] for r in rows))
    save_json(root/PARTITIONS,obj)
    save_json(root/REPORT/'partitions_summary.json',dict(labels=labels,provenance=provenance,
        partitions={name:{k:v for k,v in entry.items() if k!='ids'} for name,entry in obj['partitions'].items()}))


def load_part(root,name):
    root=Path(root)
    if name not in PERIODS: raise ValueError('Unknown partition')
    if name=='final_test': verify_freeze(root)
    obj=json.loads((root/PARTITIONS).read_text(encoding='utf8'))
    meta=obj['partitions'][name]
    expected=f'{DATA}/partitions/{name}.json'
    if meta['path']!=expected: raise ValueError('Noncanonical partition path')
    path=root/expected
    if sha256(path)!=meta['sha256']: raise ValueError('Partition hash mismatch')
    rows=json.loads(path.read_text(encoding='utf8')); labels=obj['labels']; start,end=PERIODS[name]
    if (not rows or len(rows)!=meta['n'] or [r['id'] for r in rows]!=meta['ids']
        or len(set(meta['ids']))!=len(rows) or labels!=sorted(set(labels))
        or any(not start<=r['date']<=end or r['label'] not in labels for r in rows)):
        raise ValueError('Invalid partition IDs, count, dates or labels')
    return rows,labels,dict(manifest_sha256=sha256(root/PARTITIONS),partition_sha256=sha256(path))


def prediction_paths(root,model,part):
    return (Path(root)/DATA/'predictions'/f'{model}_{part}.npz',
            Path(root)/REPORT/'predictions'/f'{model}_{part}.json')


def read_predictions(root,model,part):
    root=Path(root)
    if model not in MODELS: raise ValueError('Unknown model')
    rows,labels,provenance=load_part(root,part)
    path,meta_path=prediction_paths(root,model,part)
    meta=json.loads(meta_path.read_text())
    if part=='final_test' and meta.get('freeze_sha256')!=sha256(root/FREEZE):
        raise ValueError('Prediction freeze mismatch')
    if meta.get('inference_manifest_sha256')!=verify_inference(root):
        raise ValueError('Prediction inference provenance mismatch')
    if (meta['provenance']!=provenance or meta['checkpoint_sha256']!=sha256(root/MODELS[model])
        or meta['npz_sha256']!=sha256(path)):
        raise ValueError('Prediction provenance mismatch')
    with np.load(path,allow_pickle=False) as p:
        if p['ids'].tolist()!=[r['id'] for r in rows] or p['labels'].tolist()!=labels:
            raise ValueError('Misaligned prediction IDs or labels')
        scores=p['scores'].copy()
    if scores.shape!=(len(rows),len(labels)) or not np.isfinite(scores).all(): raise ValueError('Invalid logits')
    return rows,labels,scores,meta


def predict(root,model,part):
    import gc
    root=Path(root)
    if model not in MODELS: raise ValueError('Unknown model')
    rows,labels,provenance=load_part(root,part)
    path,meta_path=prediction_paths(root,model,part)
    if path.exists() or meta_path.exists(): raise FileExistsError('Predictions already exist')
    inference_hash=verify_inference(root)
    pinned=json.loads((root/REPORT/'model_manifest.json').read_text())
    validate_bindings(root,pinned)
    texts=[r['text'] for r in rows]
    if model=='tfidf':
        import joblib
        saved=joblib.load(root/MODELS[model])
        if saved['classifier'].classes_.tolist()!=labels: raise ValueError('Classifier labels differ')
        scores=saved['classifier'].decision_function(saved['vectorizer'].transform(texts))
    else:
        import torch
        from transformers import AutoConfig,AutoTokenizer,AutoModelForSequenceClassification
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
        torch.set_num_threads(4)
        tokenizer=AutoTokenizer.from_pretrained(root/'models/distilbert-base-uncased',local_files_only=True)
        state=torch.load(root/MODELS[model],map_location='cpu',weights_only=True)
        if state['config']['labels']!=labels: raise ValueError('Checkpoint labels differ')
        config=AutoConfig.from_pretrained(root/'models/distilbert-base-uncased',num_labels=len(labels),local_files_only=True)
        network=AutoModelForSequenceClassification.from_config(config)
        network.load_state_dict(state['state_dict'],strict=True); del state
        network.cuda().eval(); outputs=[]
        with torch.no_grad():
            for start in range(0,len(texts),8):
                encoded=tokenizer(texts[start:start+8],max_length=384,truncation=True,padding='max_length',return_tensors='pt')
                scores=network(input_ids=encoded['input_ids'].cuda(),attention_mask=encoded['attention_mask'].cuda()).logits
                outputs.append(scores.float().cpu().numpy())
        scores=np.concatenate(outputs); del network; gc.collect(); torch.cuda.empty_cache()
    if scores.shape!=(len(rows),len(labels)) or not np.isfinite(scores).all(): raise ValueError('Invalid scores')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,ids=[r['id'] for r in rows],labels=labels,scores=scores)
    save_json(meta_path,dict(model=model,part=part,n=len(rows),provenance=provenance,
        checkpoint_sha256=sha256(root/MODELS[model]),npz_sha256=sha256(path),
        inference_manifest_sha256=inference_hash,
        freeze_sha256=sha256(root/FREEZE) if part=='final_test' else None))


def validate_policy(root,policy):
    from triage.calibration import calibrated_probabilities,fit_temperature
    from triage.metrics import threshold_for_coverage
    root=Path(root)
    try:
        if (set(policy['models'])!=set(MODELS) or policy['targets']!=TARGETS
            or policy['fit_partition']!='calibration' or policy['threshold_partition']!='threshold_selection'
            or policy['protocol_sha256']!=sha256(root/PROTOCOL)):
            raise ValueError('Incomplete or stale policy')
        for model,entry in policy['models'].items():
            cal,labels,x,cm=read_predictions(root,model,'calibration')
            _,ls,scores,sm=read_predictions(root,model,'threshold_selection')
            if labels!=ls: raise ValueError('Different label mappings')
            expected_fit=fit_temperature(x,np.array([labels.index(r['label']) for r in cal]))
            if (entry['fit']!=expected_fit or not entry['fit']['success']
                or entry['calibration_predictions_sha256']!=cm['npz_sha256']
                or entry['threshold_predictions_sha256']!=sm['npz_sha256']
                or set(entry['variants'])!={'raw','calibrated'}): raise ValueError('Fit or provenance mismatch')
            for variant,t in [('raw',1.),('calibrated',expected_fit['temperature'])]:
                p=entry['variants'][variant]
                thresholds={str(c):threshold_for_coverage(calibrated_probabilities(scores,t).max(1),c) for c in TARGETS}
                if p!={'temperature':t,'thresholds':thresholds}: raise ValueError('Invalid threshold policy')
    except (KeyError,TypeError) as exc: raise ValueError('Incomplete policy') from exc


def bound_paths(root):
    root=Path(root)
    paths=set(MODELS.values())|{PROTOCOL,PARTITIONS,'docs/.gitattributes',REPORT+'/.gitattributes',
        REPORT+'/policies.json',REPORT+'/source.json',REPORT+'/model_manifest.json',REPORT+'/protected_originals.json',
        REPORT+'/partitions_summary.json',INFERENCE,DATA+'/source.zip',
        'scripts/run_followup_locked.py','pyproject.toml','uv.lock','reports/selective_tapt/full/candidate_record.json'}
    paths|={f'{DATA}/partitions/{p}.json' for p in PERIODS}
    paths|={f'triage/{n}.py' for n in ['followup','followup_stats','followup_prepare','followup_report','locked_data','locked_inference','locked_triage','metrics','calibration','experiment']}
    paths|={'scripts/audit_archive.py','scripts/run_feasibility.py'}
    paths|={p.relative_to(root).as_posix() for p in (root/'models/distilbert-base-uncased').glob('*') if p.is_file()}
    protected=root/REPORT/'protected_originals.json'
    if protected.exists(): paths|=set(json.loads(protected.read_text())['files'])
    for model in MODELS:
        for part in ['calibration','threshold_selection']:
            paths|={p.relative_to(root).as_posix() for p in prediction_paths(root,model,part)}
    return sorted(paths)


def verify_freeze(root):
    root=Path(root); path=root/FREEZE
    if not path.is_file(): raise PermissionError('Final test requires a committed freeze')
    obj=json.loads(path.read_text())
    if obj.get('schema_version')!=2 or obj.get('models')!=MODELS or set(obj.get('files',{}))!=set(bound_paths(root)):
        raise ValueError('Incomplete or invalid freeze')
    validate_bindings(root,obj)
    if INFERENCE in obj['files']: verify_inference(root)
    try: committed=json.loads(_git(root,'show','HEAD:'+FREEZE))
    except Exception as exc: raise PermissionError('Freeze is not committed') from exc
    if committed!=obj: raise PermissionError('Freeze differs from committed version')
    return obj


def seal(root):
    root=Path(root); require_unsealed(root)
    verify_inference(root)
    validate_bindings(root,json.loads((root/REPORT/'protected_originals.json').read_text()))
    validate_policy(root,json.loads((root/REPORT/'policies.json').read_text()))
    obj=dict(schema_version=2,models=MODELS,code_commit=_git(root,'rev-parse','HEAD').decode().strip(),
        files={p:sha256(root/p) for p in bound_paths(root)},test_use='Report all comparisons; no tuning')
    save_json(root/FREEZE,obj)
    return obj
