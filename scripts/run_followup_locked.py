"""Explicit stages; final inference requires a committed, unchanged freeze."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
from triage.experiment import save_json
from triage.followup import *
from triage.calibration import calibrated_probabilities,fit_temperature
from triage.metrics import threshold_for_coverage
from triage.locked_triage import evaluate_variant,aggregate_for_report


def fit():
    require_unsealed(ROOT)
    path=ROOT/REPORT/'policies.json'
    if path.exists(): raise FileExistsError('Policy already fitted')
    obj=dict(models={},targets=TARGETS,fit_partition='calibration',threshold_partition='threshold_selection',protocol_sha256=sha256(ROOT/PROTOCOL))
    diagnostics={}
    for model in MODELS:
        rows,labels,x,cm=read_predictions(ROOT,model,'calibration')
        selected,ls,xs,sm=read_predictions(ROOT,model,'threshold_selection')
        if labels!=ls: raise ValueError('Labels differ')
        fitted=fit_temperature(x,np.array([labels.index(r['label']) for r in rows]))
        entry=dict(fit=fitted,calibration_predictions_sha256=cm['npz_sha256'],threshold_predictions_sha256=sm['npz_sha256'],variants={})
        diagnostics[model]={}
        for variant,t in [('raw',1.),('calibrated',fitted['temperature'])]:
            prob=calibrated_probabilities(xs,t)
            thresholds={str(c):threshold_for_coverage(prob.max(1),c) for c in TARGETS}
            entry['variants'][variant]=dict(temperature=t,thresholds=thresholds)
            diagnostics[model][variant],_=aggregate_for_report(evaluate_variant(labels,selected,prob,thresholds,xs,t))
        obj['models'][model]=entry
        print(json.dumps(dict(model=model,temperature=fitted['temperature'],boundary=fitted['boundary'])),flush=True)
    validate_policy(ROOT,obj)
    save_json(path,obj); save_json(ROOT/REPORT/'selection_diagnostics.json',diagnostics)


def evaluate():
    from triage.followup_stats import paired_summary
    path=ROOT/REPORT/'final_results.json'
    if path.exists(): raise FileExistsError('Outcomes already computed; use report stage')
    verify_freeze(ROOT)
    policies=json.loads((ROOT/REPORT/'policies.json').read_text())
    report=dict(stage='HISTORICAL APRIL 2025 REPRODUCTION; PREVIOUSLY OBSERVED TEST; NO TUNING',freeze_sha256=sha256(ROOT/FREEZE),models={},comparisons={},uncertainty_by_model={})
    probabilities={}; thresholds={}; examples={}; ids=None
    for model in MODELS:
        rows,labels,scores,meta=read_predictions(ROOT,model,'final_test')
        current=[r['id'] for r in rows]
        if ids is not None and ids!=current: raise ValueError('Model populations differ')
        ids=current; y=np.array([labels.index(r['label']) for r in rows])
        report['models'][model]={}
        for variant,policy in policies['models'][model]['variants'].items():
            prob=calibrated_probabilities(scores,policy['temperature'])
            result=evaluate_variant(labels,rows,prob,policy['thresholds'],scores,policy['temperature'])
            result['mean_equal_coverage_risk']=float(np.mean(list(result['equal_coverage_risk'].values())))
            report['models'][model][variant],examples[model+'/'+variant]=aggregate_for_report(result)
            probabilities[model,variant]=prob; thresholds[model,variant]=policy['thresholds']
    for variant in ['calibrated','raw']:
        for comparator in ['transformer','tfidf']:
            print('BOOTSTRAP',variant,'tapt_minus_'+comparator,flush=True)
            summary=paired_summary(y,probabilities['tapt',variant],probabilities[comparator,variant],thresholds['tapt',variant],thresholds[comparator,variant])
            report['comparisons'][variant+'/tapt_minus_'+comparator]=summary
            report['uncertainty_by_model'].setdefault(variant,{})['tapt']=summary['model_a']
            report['uncertainty_by_model'][variant][comparator]=summary['model_b']
    report['primary_family']=['calibrated/tapt_minus_transformer','calibrated/tapt_minus_tfidf']
    report['n']=len(y); report['labels']=labels
    save_json(ROOT/DATA/'high_confidence_errors.json',examples)
    save_json(path,report)
    print('FINAL EVALUATION COMPLETE',report['n'],flush=True)


def main():
    from triage.reproduction_data import require_workspace
    require_workspace(ROOT)
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','calibration','threshold_selection','fit','seal','final_test','evaluate','report'])
    args=p.parse_args()
    if args.stage=='prepare':
        from triage.followup_prepare import prepare
        prepare(ROOT)
    elif args.stage in PERIODS:
        if args.stage!='final_test':
            require_unsealed(ROOT); pin_inference(ROOT)
        for model in MODELS:
            a,b=prediction_paths(ROOT,model,args.stage)
            if a.exists() and b.exists():
                read_predictions(ROOT,model,args.stage); print('VERIFIED CACHE',model,args.stage,flush=True)
            else:
                print('PREDICTING',model,args.stage,flush=True); predict(ROOT,model,args.stage)
                print('DONE',model,args.stage,flush=True)
    elif args.stage=='fit': fit()
    elif args.stage=='seal': seal(ROOT); print('SEALED; commit freeze.json before final inference')
    elif args.stage=='evaluate': evaluate()
    elif args.stage=='report':
        from triage.followup_report import render
        render(ROOT)


if __name__=='__main__': main()
