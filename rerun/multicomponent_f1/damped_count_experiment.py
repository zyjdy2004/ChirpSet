"""Equal-capacity profiled location controls with frozen data and branch objective."""
from pathlib import Path
import argparse
import json
import os
import shutil
import zipfile
import numpy as np
import torch
from scipy.optimize import brentq
import count_branch_experiment as runner
from damped_count_model import DampedCountNet
from damped_count_checks import verify as verify_core
from localization_objective import objective
from count_branch_decision import moments,decide
from collect_lag_set import replay as replay_original
from collect_coherent_search import group_metrics
from audit_set_results import count
from set_experiment import batch_data
from pilot import dump,digest

from profile_count_experiment import sources as parent_sources


def protocol():
    return json.loads(Path(__file__).with_name('damped_count_protocol.json').read_text())


def sources():
    return dict(parent_sources(),**{n:digest(Path(__file__).with_name(n)) for n in
        ('damped_count_model.py','damped_count_checks.py','damped_count_experiment.py','damped_count_protocol.json',
         'damped_location.py','profiled_location.py','profiled_location_checks.py','localization_objective.py','count_branch_decision.py','collect_lag_set.py',
         'collect_coherent_search.py','audit_set_results.py','set_experiment.py')})


def loss(outputs,truth,k):
    return objective(outputs,None,truth,k)


def verify(a):
    assert not (a.out/'verification.json').exists()
    verify_core(a,sources(),protocol(),runner.predict)


def train(a):
    check=json.loads((a.out/'verification.json').read_text())
    assert check['protocol']==protocol()
    assert check['data_sha256']=={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')}
    created=[]
    def construct(variant):
        model=DampedCountNet(variant);created.append(model);return model
    runner.CountBranchNet=construct
    runner.train(a)
    assert len(created)==1
    counts=created[0].training_guard_counts.cpu().tolist()
    assert sum(counts)==4096*40*10*4
    dump(a.out/a.variant/'training_guard_trace.json',dict(choices_full_half_quarter_zero=counts,
        hypothesis_substeps=sum(counts),positive_step_fraction=1-counts[-1]/sum(counts)))


def replay(pred,data):
    p,q,pi=[pred[k] for k in ('parameters','quality','cardinality')]
    assert p.shape==(len(data['k']),10,10,2)
    assert np.isfinite(p).all() and np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
    np.testing.assert_allclose(pi.sum(-1),1,atol=1e-6)
    mu,expected=moments(q,pi)
    size=np.arange(1,11)
    ratio=brentq(lambda r:np.maximum((2*mu-r*size).max(1),0).sum()-r*expected.sum(),0,1,xtol=1e-14)
    raw,_,score=decide(mu,expected,ratio)
    cutoff=max(0.,float(np.sort(score[data['k']==0])[-3]))
    chosen,_,score_again=decide(mu,expected,ratio,cutoff)
    np.testing.assert_array_equal(score,score_again)
    def counts(selection):
        return np.array([count(pp[n-1,:n] if n else np.empty((0,2)),gt[:k]) for pp,n,gt,k in zip(p,selection,data['truth'],data['k'])])
    rows,rawrows=counts(chosen),counts(raw)
    metrics,_=group_metrics(rows,data);rawmetrics,_=group_metrics(rawrows,data)
    return dict(metrics=metrics,raw_metrics=rawmetrics,ratio=ratio,h0_cutoff=cutoff),rows,rawrows,dict(
        selected_count=chosen,raw_count=raw,predicted_matched_count=mu,expected_count=expected,nonempty_score=score)


def collect(a):
    data=dict(np.load(a.models/'validation_queries.npz'))
    ls=json.loads((a.ls/'comparison.json').read_text())
    assert ls['input_sha256']==digest(a.models/'validation_queries.npz')
    rows={'LS_interval':np.load(a.ls/'original.npz')['intervals_counts']}
    metrics={'LS_interval':group_metrics(rows['LS_interval'],data)[0]}
    old,rows['original'],_,_=replay_original(a.models/'learned',data)
    metrics['original']=old['metrics']
    bounded,rows['bounded_count'],_,_=replay(dict(np.load(a.bounded/'branches/validation_predictions.npz')),data)
    metrics['bounded_count']=bounded['metrics']
    previous=json.loads((a.bounded/'comparison.json').read_text())['metrics']['branches_bounded']
    for group in ('signal','middle','high','low'):
        assert metrics['bounded_count'][group]==previous[group]
    previous_feedback,rows['profile_feedback'],_,_=replay(dict(np.load(a.reference/'feedback/validation_predictions.npz')),data)
    metrics['profile_feedback']=previous_feedback['metrics']
    details,initials,streams={},{},[]
    for variant in protocol()['variants']:
        folder=a.out/variant
        init=json.loads((folder/'initialization.json').read_text())
        done=json.loads((folder/'done.json').read_text())
        history=json.loads((folder/'history.json').read_text())
        ck=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
        assert init['sources']==done['sources']==ck['sources']==sources()
        assert init['protocol']==protocol() and ck['initialization']==init
        assert init['data_sha256']=={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')}
        assert done['status']=='complete' and done['checkpoint_sha256']==digest(folder/'model.pth')
        assert len(history)==40 and ck['epoch']==min(history,key=lambda r:r['validation_loss'])['epoch']
        initials[variant]=init['full_state_sha256'];streams.append([r['batch_sha256'] for r in history])
        report,rows[variant],rows[variant+'_raw'],decision=replay(dict(np.load(folder/'validation_predictions.npz')),data)
        metrics[variant]=report.pop('metrics');metrics[variant+'_raw']=report.pop('raw_metrics')
        details[variant]=dict(report,epoch=ck['epoch'],seconds=done['seconds'])
        np.savez_compressed(a.out/(variant+'_decision.npz'),**decision)
    assert len(set(initials.values()))==1 and streams[0]==streams[1]
    assert streams[0]==[r['batch_sha256'] for r in json.loads((a.models/'learned/history.json').read_text())]
    settings=protocol()['advance'];gates={};relative={}
    for variant in protocol()['variants']:
        m=metrics[variant]
        relative[variant]=m['signal']['f1']/metrics['LS_interval']['signal']['f1']-1
        gates[variant]=dict(relative_strong_LS=relative[variant]>=settings['relative_F1_gain_over_strong_LS'],
            profile_feedback_gain=m['signal']['f1']-metrics['profile_feedback']['signal']['f1']>=settings['gain_over_profile_feedback'],
            middle_gain=m['middle']['f1']-metrics['original']['middle']['f1']>=settings['middle_gain_over_original'],
            h0_count=m['noise']['nonempty']<=settings['maximum_h0_nonempty_records'])
    effect=metrics['coordinate']['signal']['f1']-metrics['uniform']['signal']['f1']
    dump(a.out/'comparison.json',dict(status='complete',sources=sources(),metrics=metrics,details=details,
        conditions=gates,relative_strong_LS=relative,advance={k:all(v.values()) for k,v in gates.items()},
        coordinate_effect=effect,mechanism_passed=effect>=settings['coordinate_gain_over_uniform'],scope=protocol()['scope']))
    np.savez_compressed(a.out/'replayed_counts.npz',**rows)
    print(json.dumps(dict(gates=gates,relative=relative,coordinate_effect=effect,
        metrics={k:dict(f1=v['signal']['f1'],middle=v['middle']['f1'],h0=v['noise']['nonempty']) for k,v in metrics.items()})),flush=True)


def audit(a):
    data=batch_data(dict(np.load(a.models/'validation_queries.npz')))
    checks={}
    for variant in protocol()['variants']:
        folder=a.out/variant
        ck=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
        assert ck['sources']==sources()
        model=DampedCountNet(variant).cuda();model.load_state_dict(ck['model'])
        p,q,pi,value=runner.predict(model,data)
        saved=np.load(folder/'validation_predictions.npz')
        for name,array in [('parameters',p),('quality',q),('cardinality',pi)]:
            np.testing.assert_array_equal(saved[name],array)
        assert abs(value-ck['validation_loss'])<1e-10
        checks[variant]=dict(all512_predictions_exact=True,loss=value)
    dump(a.out/'audit.json',dict(status='passed',sources=sources(),checks=checks))
    print('AUDIT_PASSED',flush=True)


def freeze(a):
    assert json.loads((a.out/'comparison.json').read_text())['sources']==sources()
    audit=json.loads((a.out/'audit.json').read_text())
    assert audit['status']=='passed' and audit['sources']==sources()
    root=Path(__file__).resolve().parents[2];dest=a.out/'launches';dest.mkdir(exist_ok=True)
    for p in (root/'results/gidlund_20261124/launches').glob('damped_count_*'):
        shutil.copy2(p,dest/p.name)
    with zipfile.ZipFile(a.out/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*protocol.json')):
            z.write(p,p.relative_to(root))
        for name in ('model.py','gen_data_unified.py','rerun/gidlund_20261124/chirp_ls.py','rerun/gidlund_20261124/ls_detection.py','rerun/gidlund_20261124/launch_remote.py'):
            z.write(root/name,name)
    files={p.relative_to(a.out).as_posix():digest(p) for p in a.out.rglob('*') if p.is_file() and p.name!='evidence_manifest.json'}
    dump(a.out/'evidence_manifest.json',dict(status='passed',files=files))
    print(json.dumps(dict(files=len(files),bytes=sum((a.out/p).stat().st_size for p in files))),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['verify','train','collect','audit','freeze'],required=True)
    ap.add_argument('--variant',choices=['uniform','coordinate'])
    for name in ('models','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    for name in ('bounded','ls','reference'):
        ap.add_argument('--'+name,type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    runner.sources=sources;runner.protocol=protocol;runner.CountBranchNet=DampedCountNet;runner.branch_loss=loss
    dict(verify=verify,train=train,collect=collect,audit=audit,freeze=freeze)[a.mode](a)


if __name__=='__main__':
    main()
