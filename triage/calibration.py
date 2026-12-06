"""Single-temperature scaling and explicitly defined probability diagnostics."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


def _scores(scores):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=2 or len(x)==0 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError('Invalid class scores')
    return x


def _targets(y,x):
    y=np.asarray(y)
    if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>=x.shape[1]).any():
        raise ValueError('Invalid targets')
    return y


def calibrated_probabilities(scores,temperature=1.):
    x=_scores(scores)
    if not np.isfinite(temperature) or temperature<=0: raise ValueError('Invalid temperature')
    return np.exp(log_softmax(x/temperature,axis=1))


def fit_temperature(scores,y):
    x=_scores(scores); y=_targets(y,x)
    def objective(log_t):
        return float(-log_softmax(x/np.exp(log_t),axis=1)[np.arange(len(y)),y].mean())
    result=minimize_scalar(objective,bounds=(np.log(.05),np.log(20.)),method='bounded',options={'xatol':1e-8})
    if not result.success or not np.isfinite(result.fun): raise RuntimeError('Temperature optimization failed')
    t=float(np.exp(result.x))
    return dict(temperature=t,success=True,nll_before=objective(0),nll_after=objective(result.x),
                boundary=bool(t<.0501 or t>19.99),n=len(y),method='bounded log-T; unweighted calibration NLL')


def probability_metrics(prob,y,scores=None,temperature=1.):
    p=_scores(prob); y=_targets(y,p)
    if (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1): raise ValueError('Invalid probabilities')
    conf=p.max(1); correct=p.argmax(1)==y
    indices=np.minimum((conf*10).astype(int),9)
    bins=[]
    for i in range(10):
        mask=indices==i; n=int(mask.sum())
        bins.append(dict(lower=i/10,upper=(i+1)/10,n=n,
            confidence=float(conf[mask].mean()) if n else None,
            accuracy=float(correct[mask].mean()) if n else None))
    if scores is not None:
        x=_scores(scores)
        if x.shape!=p.shape or not np.allclose(calibrated_probabilities(x,temperature),p):
            raise ValueError('Scores and probabilities disagree')
        nll=float(-log_softmax(x/temperature,axis=1)[np.arange(len(y)),y].mean())
    else:
        truth_p=p[np.arange(len(y)),y]
        if (truth_p==0).any(): raise ValueError('Zero true-class probability requires original scores for NLL')
        nll=float(-np.log(truth_p).mean())
    return dict(nll=nll,
                brier=float(np.square(p-np.eye(p.shape[1])[y]).sum(1).mean()),
                ece=float(sum(b['n']/len(y)*abs(b['accuracy']-b['confidence']) for b in bins if b['n'])),bins=bins)
