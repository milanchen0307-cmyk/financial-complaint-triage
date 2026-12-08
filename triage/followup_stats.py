"""Paired frozen-model uncertainty, including the prespecified mean endpoint."""
import numpy as np
from triage.locked_triage import equal_coverage_risk


def _f1(y,p,k):
    matrix=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    numerator=2*np.diag(matrix); denominator=matrix.sum(0)+matrix.sum(1)
    return float(np.divide(numerator,denominator,out=np.zeros(k,dtype=float),where=denominator!=0).mean())


def paired_summary(y,a,b,ta,tb,reps=2000,seed=42):
    y=np.asarray(y); k=a.shape[1]; n=len(y)
    pa,pb=a.argmax(1),b.argmax(1); ea,eb=pa!=y,pb!=y
    masks={c:(a.max(1)>=ta[c],b.max(1)>=tb[c]) for c in ta}
    def values(idx):
        per={}; absolute_a={}; absolute_b={}
        for c,(ma,mb) in masks.items():
            aa,bb=ma[idx],mb[idx]
            ra=equal_coverage_risk(y[idx],a[idx],float(c)); rb=equal_coverage_risk(y[idx],b[idx],float(c))
            absolute_a[c]=dict(equal_coverage_risk=ra,fixed_threshold_coverage=float(aa.mean()),fixed_threshold_risk=float(ea[idx][aa].mean()) if aa.any() else None)
            absolute_b[c]=dict(equal_coverage_risk=rb,fixed_threshold_coverage=float(bb.mean()),fixed_threshold_risk=float(eb[idx][bb].mean()) if bb.any() else None)
            per[c]=dict(equal_coverage_risk_delta=ra-rb,
                fixed_threshold_coverage_delta=float(aa.mean()-bb.mean()),
                fixed_threshold_risk_delta=float(ea[idx][aa].mean()-eb[idx][bb].mean()) if aa.any() and bb.any() else None)
        return dict(mean_equal_coverage_risk_delta=float(np.mean([r['equal_coverage_risk_delta'] for r in per.values()])),
                    macro_f1_delta=_f1(y[idx],pa[idx],k)-_f1(y[idx],pb[idx],k),per_coverage=per,
                    model_a=dict(per_coverage=absolute_a,mean_equal_coverage_risk=float(np.mean([v['equal_coverage_risk'] for v in absolute_a.values()])),macro_f1=_f1(y[idx],pa[idx],k)),
                    model_b=dict(per_coverage=absolute_b,mean_equal_coverage_risk=float(np.mean([v['equal_coverage_risk'] for v in absolute_b.values()])),macro_f1=_f1(y[idx],pb[idx],k)))
    point=values(np.arange(n)); draws=[]; rng=np.random.default_rng(seed)
    for _ in range(reps): draws.append(values(rng.integers(0,n,n)))
    def interval(value,samples,adjusted=False):
        valid=[s for s in samples if s is not None]
        out=dict(estimate=value,ci95=np.quantile(valid,[.025,.975]).tolist() if valid else None,valid_draws=len(valid),requested_draws=reps)
        if adjusted: out['ci97_5']=np.quantile(valid,[.0125,.9875]).tolist() if valid else None
        return out
    output=dict(mean_equal_coverage_risk_delta=interval(point['mean_equal_coverage_risk_delta'],[d['mean_equal_coverage_risk_delta'] for d in draws],True),
                macro_f1_delta=interval(point['macro_f1_delta'],[d['macro_f1_delta'] for d in draws]),
                per_coverage={c:{metric:interval(value,[d['per_coverage'][c][metric] for d in draws]) for metric,value in p.items()} for c,p in point['per_coverage'].items()})
    for model in ['model_a','model_b']:
        output[model]={metric:interval(point[model][metric],[d[model][metric] for d in draws]) for metric in ['mean_equal_coverage_risk','macro_f1']}
        output[model]['per_coverage']={c:{metric:interval(value,[d[model]['per_coverage'][c][metric] for d in draws]) for metric,value in row.items()} for c,row in point[model]['per_coverage'].items()}
    return output
