"""Minimum expected F1 loss for an independent-Bernoulli candidate posterior.

No manual confidence threshold. This is a decision-rule diagnostic, not a claim
that candidate posteriors are calibrated or that duplicates are independent.
"""
from pathlib import Path
import argparse
import itertools
import numpy as np
from pilot import counts,summarize,dump,digest


def select(probability):
    p=np.asarray(probability,dtype=float)
    if not len(p):return np.array([],int),np.array([1.])
    order=np.argsort(-p);p=p[order];q=len(p)
    contribution=np.zeros((q,q))
    for i in range(q):
        distribution=np.array([1.])
        for j in range(q):
            if j==i:continue
            distribution=np.convolve(distribution,[1-p[j],p[j]])
        for k in range(1,q+1):
            contribution[i,k-1]=2*p[i]*np.sum(distribution/(k+1+np.arange(q)))
    expected=np.r_[np.prod(1-p),[contribution[:k,k-1].sum() for k in range(1,q+1)]]
    k=int(expected.argmax())
    return order[:k],expected


def validate():
    p=np.array([.1,.7,.4,.9,.05,.3]);order=np.argsort(-p)
    exact=np.zeros(len(p)+1)
    for truth in itertools.product([0,1],repeat=len(p)):
        truth=np.array(truth);weight=np.prod(np.where(truth,p,1-p))
        for k in range(len(p)+1):
            den=k+truth.sum();f1=2*truth[order[:k]].sum()/den if den else 1.
            exact[k]+=weight*f1
    _,computed=select(p)
    np.testing.assert_allclose(exact,computed,rtol=0,atol=1e-12)
    return float(abs(exact-computed).max())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    error=validate();data=dict(np.load(a.out/'test.npz'));previous=np.load(a.out/'test_predictions.npz')
    results={};saved={}
    for name in ('heatmap_joint','coherent_joint'):
        prob=previous[name+'|probability'];rows=[];cardinalities=[]
        for p,v,z,gt,k in zip(data['parameters'],data['valid'],prob,data['truth'],data['k']):
            ids=np.flatnonzero(v);selected,_=select(z[ids]);chosen=ids[selected]
            rows.append(counts(p[chosen],gt[:k]));cardinalities.append(len(chosen))
        rows=np.array(rows);cardinalities=np.array(cardinalities);saved[name]=rows;saved[name+'|K']=cardinalities
        results[name]={}
        for group in ('all','mixed'):
            ix=np.arange(len(rows)) if group=='all' else np.flatnonzero(data['groups']==group)
            results[name][group]=dict(**summarize(rows[ix]),count_mae=float(abs(cardinalities[ix]-data['k'][ix]).mean()))
    np.savez_compressed(a.out/'set_decision.npz',**saved)
    dump(a.out/'set_decision.json',dict(status='complete',enumeration_check_max_error=error,results=results,
         test_sha256=digest(a.out/'test.npz'),rule='maximize expected per-record F1 under independent Bernoulli slot posterior',
         scope='Post-hoc decision diagnostic on the completed pilot. No fitted threshold. Independence/calibration unproven.'))
    print(results)


if __name__=='__main__':main()
