"""Replay posterior decisions, low-H0 screen and matching independently."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from scipy.optimize import brentq
from audit_set_results import count,summary
from collect_coherent_search import group_metrics
from lag_set_experiment import protocol,sources
from pilot import dump,digest


def replay(folder,data):
    pred=np.load(folder/'validation_predictions.npz');q=pred['quality'].astype(float);pi=pred['cardinality'].astype(float)
    assert np.isfinite(pred['parameters']).all() and (q>=0).all() and (q<=1).all()
    np.testing.assert_allclose(pi.sum(-1),1,atol=1e-6)
    capped=q*np.minimum(1,np.arange(33)[None,None,:]/np.maximum(q.sum(1,keepdims=True),1e-12))
    confidence=(capped*pi[:,None]).sum(-1)
    np.testing.assert_allclose(confidence,pred['confidence'],atol=1e-6)
    expected=(pi*np.arange(33)).sum()
    ratio=brentq(lambda r:np.maximum(2*confidence[data['valid']]-r,0).sum()-r*expected,0,1,xtol=1e-14)
    selected=(confidence>ratio/2)&data['valid']
    np.testing.assert_array_equal(selected,pred['micro_selected'])
    rawrows=np.array([count(p[m],truth[:k]) for p,m,truth,k in zip(pred['parameters'],selected,data['truth'],data['k'])])
    np.testing.assert_allclose(rawrows,pred['micro_counts'],atol=1e-8)
    # Same rank-based H0 screen applied to per-candidate confidence, matching
    # the existing FrFT-set detector's independent-calibration statistic.
    h0max=confidence[data['k']==0].max(-1)
    cutoff=max(ratio/2,float(np.sort(h0max)[-3]));chosen=(confidence>cutoff)&data['valid']
    rows=np.array([count(p[m],truth[:k]) for p,m,truth,k in zip(pred['parameters'],chosen,data['truth'],data['k'])])
    scores,_=group_metrics(rows,data);rawscores,_=group_metrics(rawrows,data)
    return dict(metrics=scores,raw_metrics=rawscores,f1_cutoff=ratio/2,h0_screened_cutoff=cutoff),rows,rawrows,chosen


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--models',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);a=ap.parse_args()
    data=dict(np.load(a.models/'validation_queries.npz'))
    old=json.loads((a.reference/'comparison.json').read_text())
    metrics={'LS10':old['metrics']['original_LS10']};details={};rows={};inits=[];stream=json.loads((a.models/'learned/history.json').read_text())
    masks={}
    for variant in ('original','energy','complex'):
        folder=a.models/'learned' if variant=='original' else a.out/variant
        report,rows[variant],rows[variant+'_raw'],masks[variant]=replay(folder,data)
        metrics[variant]=report['metrics'];metrics[variant+'_raw']=report['raw_metrics']
        details[variant]={k:v for k,v in report.items() if k not in ('metrics','raw_metrics')}
        record=json.loads((folder/'validation_summary.json').read_text())
        assert record['checkpoint_sha256']==digest(folder/'model.pth')
        if variant=='original':continue
        done=json.loads((folder/'done.json').read_text());init=json.loads((folder/'initialization.json').read_text());inits.append(init)
        assert done['status']=='complete' and done['sources']==sources() and init['protocol']==protocol()
        assert init['data_sha256']=={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')}
        history=json.loads((folder/'history.json').read_text());assert len(history)==40
        assert [r['batch_sha256'] for r in history]==[r['batch_sha256'] for r in stream]
        ckpt=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
        assert ckpt['sources']==sources() and ckpt['initialization']==init
        assert ckpt['epoch']==min(history,key=lambda r:r['validation_loss'])['epoch']
        details[variant].update(epoch=ckpt['epoch'],validation_loss=record['loss'],seconds=done['seconds'])
    assert inits[0]['full_state_sha256']==inits[1]['full_state_sha256']
    assert inits[0]['parameters']==inits[1]['parameters']
    s=protocol()['advance'];relative={v:metrics[v]['signal']['f1']/metrics['LS10']['signal']['f1']-1 for v in ('energy','complex')}
    gain=metrics['complex']['signal']['f1']-metrics['energy']['signal']['f1']
    gates=dict(relative_LS_gain=relative['complex']>=s['relative_F1_gain_over_LS10'],
        complex_gain=gain>=s['complex_gain_over_energy'],
        middle_gain=metrics['complex']['middle']['f1']-metrics['original']['middle']['f1']>=s['middle_gain_over_original'],
        h0_count=metrics['complex']['noise']['nonempty']<=s['maximum_h0_nonempty_records'])
    result=dict(status='complete',sources=sources(),collector_sha256=digest(__file__),metrics=metrics,selection=details,
        relative_gain_over_LS10=relative,complex_gain=gain,conditions=gates,advance=all(gates.values()),
        identical_initialization_and_batches=True,parameters=inits[0]['parameters'],
        input_sha256=digest(a.models/'validation_queries.npz'),reference_comparison_sha256=digest(a.reference/'comparison.json'),scope=protocol()['scope'])
    dump(a.out/'comparison.json',result);np.savez_compressed(a.out/'replayed_counts.npz',**rows)
    np.savez_compressed(a.out/'screened_selections.npz',**masks)
    print(json.dumps(dict(conditions=gates,relative_gain_over_LS10=relative,complex_gain=gain,selection=details,
        metrics={k:dict(f1=v['signal']['f1'],middle=v['middle']['f1'],h0=v['noise']['nonempty']) for k,v in metrics.items()}),indent=2),flush=True)


if __name__=='__main__':main()
