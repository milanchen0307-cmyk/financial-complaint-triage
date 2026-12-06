"""Prespecified referral summaries and paired fixed-model uncertainty."""
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score,f1_score,classification_report
from triage.metrics import selective_metrics,risk_coverage_curve
from triage.calibration import probability_metrics


def equal_coverage_risk(y,prob,coverage):
    if not 0<coverage<=1: raise ValueError('Coverage outside (0,1]')
    p=np.asarray(prob); y=np.asarray(y); confidence=p.max(1)
    order=np.argsort(-confidence,kind='stable'); ranked=confidence[order]
    ends=np.r_[np.flatnonzero(ranked[:-1]!=ranked[1:]),len(y)-1]
    errors=np.cumsum((p.argmax(1)!=y)[order])
    target=coverage*len(y)
    return float(np.interp(target,np.r_[0,ends+1],np.r_[0,errors[ends]])/target)


def evaluate_variant(labels,rows,prob,thresholds,scores=None,temperature=1.):
    y=np.array([labels.index(r['label']) for r in rows]); pred=prob.argmax(1); conf=prob.max(1)
    diagnostics=probability_metrics(prob,y,scores,temperature)
    result=dict(n=len(y),accuracy=float(accuracy_score(y,pred)),
        macro_f1=float(f1_score(y,pred,labels=np.arange(len(labels)),average='macro',zero_division=0)),
        classification_report=classification_report(y,pred,labels=np.arange(len(labels)),target_names=labels,output_dict=True,zero_division=0),
        probability=diagnostics,random_referral_expected_risk=float(np.mean(y!=pred)),thresholds={},
        curve=risk_coverage_curve(y,pred,conf),equal_coverage_risk={})
    for target,threshold in thresholds.items():
        m=selective_metrics(y,pred,conf,threshold)
        m['target_coverage']=float(target); m['per_category']={}
        for k,label in enumerate(labels):
            mask=y==k
            m['per_category'][label]=dict(n=int(mask.sum()),**selective_metrics(y[mask],pred[mask],conf[mask],threshold)) if mask.any() else dict(n=0,coverage=None,review_rate=None,risk=None,accepted=0,errors=0)
        result['thresholds'][target]=m
        result['equal_coverage_risk'][target]=equal_coverage_risk(y,prob,float(target))
    indices=sorted(np.flatnonzero(pred!=y),key=lambda i:(-conf[i],rows[i]['id']))[:5]
    result['high_confidence_errors']=[dict(id=rows[i]['id'],recorded_label=labels[y[i]],predicted_label=labels[pred[i]],confidence=float(conf[i])) for i in indices]
    pairs=Counter((labels[a],labels[b]) for a,b in zip(y,pred) if a!=b)
    result['error_category_pairs']=[dict(recorded_label=a,predicted_label=b,n=n)
        for (a,b),n in sorted(pairs.items(),key=lambda item:(-item[1],item[0]))]
    return result


def aggregate_for_report(result):
    return {k:v for k,v in result.items() if k!='high_confidence_errors'},result['high_confidence_errors']


def paired_risk_bootstrap(y,p_a,p_b,thresholds_a,thresholds_b,reps=2000,seed=42):
    """Delta is A minus B. One sampled ID vector is shared by both policies."""
    y=np.asarray(y); n=len(y); keys=list(thresholds_a)
    if set(keys)!=set(thresholds_b): raise ValueError('Different target grids')
    errors=[p.argmax(1)!=y for p in [p_a,p_b]]
    masks=[{k:p.max(1)>=ts[k] for k in keys} for p,ts in [(p_a,thresholds_a),(p_b,thresholds_b)]]
    samples={k:{'fixed_threshold_risk_delta':[],'fixed_threshold_coverage_delta':[],
                'equal_coverage_risk_delta':[]} for k in keys}
    def point(k,idx):
        accepted=[m[k][idx] for m in masks]
        risks=[float(e[idx][a].mean()) if a.any() else None for e,a in zip(errors,accepted)]
        return dict(fixed_threshold_risk_delta=risks[0]-risks[1] if None not in risks else None,
            fixed_threshold_coverage_delta=float(accepted[0].mean()-accepted[1].mean()),
            equal_coverage_risk_delta=equal_coverage_risk(y[idx],p_a[idx],float(k))-equal_coverage_risk(y[idx],p_b[idx],float(k)))
    estimates={k:point(k,np.arange(n)) for k in keys}
    rng=np.random.default_rng(seed)
    for _ in range(reps):
        idx=rng.integers(0,n,n)
        for k in keys:
            for name,value in point(k,idx).items():
                if value is not None: samples[k][name].append(value)
    return {k:{name:dict(estimate=estimates[k][name],ci95=np.quantile(values,[.025,.975]).tolist() if values else None,
                        valid_draws=len(values),requested_draws=reps) for name,values in measures.items()} for k,measures in samples.items()}
