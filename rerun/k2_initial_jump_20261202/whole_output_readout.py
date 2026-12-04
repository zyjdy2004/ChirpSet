"""Choose between two frozen estimation pipelines on independent simulated observations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import consensus_readout as consensus

component=consensus.component
pursuit=consensus.pursuit
joint=consensus.joint
TRAIN_SEED=836552101
TEST_SEED=836552201
TRAIN=[dict(s,n=n) for s,n in zip(pursuit.TEST,(768,512,512,256))]
TEST=[dict(s,n=n) for s,n in zip(pursuit.TEST,(1024,512,512,512))]
ARMS=("LS","learned","routed")
EPOCHS=64
STRICT_BONUS=.30


def load_models():
    out=joint.base.AREA/"consensus_readout_gpu_v1"
    meta=json.loads((out/"summary.json").read_text())
    weight=out/"consensus.pt"
    assert joint.data.digest(weight)==meta["checkpoints"]["consensus"]
    old,cut,ls_cut=consensus.frozen_control()
    return pursuit.control_models(),component.load(weight),old,cut,ls_cut


@torch.inference_mode()
def compare_features(solver,signals,positions,counts):
    """Linear fits and cross-estimator spatial distances for the two complete sets."""
    result=np.zeros((len(signals),2,9),dtype=np.float32)
    for arm in range(2):
        for k in range(1,11):
            rows=np.flatnonzero(counts[:,arm]==k)
            for first in range(0,len(rows),32):
                r=rows[first:first+32]
                p=positions[r,arm,:k]
                other=positions[r,1-arm]
                d=np.linalg.norm((p[:,:,None]-other[:,None])/[64.,256.],axis=-1)
                d=np.where(np.arange(10)<counts[r,1-arm,None,None],d,np.inf).min(-1)
                obs=torch.as_tensor(signals[r],device="cuda",dtype=torch.complex128)
                pts=torch.as_tensor(p,device="cuda",dtype=torch.float64)
                res,amp=solver.evaluate(obs,pts)
                noise=res.abs().square().mean(1).clamp_min(1e-16)
                raw=obs.abs().square().mean(1).clamp_min(1e-16)
                A=solver.atoms(pts)
                gain=component.conditional_gain(A.mH@A,amp).clamp_min(0.)
                scaled=amp.abs()/noise.sqrt()[:,None]
                stats=torch.stack(((noise/raw).log(),scaled.amin(1).log1p(),scaled.amax(1).log1p(),
                    scaled.mean(1).log1p(),(gain.amin(1)/noise).log1p(),
                    (gain.amax(1)/noise).log1p(),(gain.mean(1)/noise).log1p()),1).cpu().numpy()
                result[r,arm]=np.column_stack((stats,(d<.05).mean(1),d.clip(0,1).mean(1)))
    return result


def produce(a,models,archive_ls=None):
    bank,head,old,cut,ls_cut=models
    x,f,v,p,w=consensus.prepare(bank,a)
    old_u=pursuit.utility(old,x,f,len(consensus.ORDERS))
    index=old_u.argmax(1)
    rows=np.arange(len(p))
    original_k=consensus.ORDERS[index]
    emits=old_u.max(1)>cut
    loc,size,s,action=component.predictions(head,x,f,consensus.feature_view(v,w,"consensus"),p)["whole"]
    new_p,new_k=consensus.protect(emits,original_k,p[rows,index],size,loc)
    ls,rss=archive_ls if archive_ls is not None else joint.fresh_ls(bank[1],a["signals"])
    ls_k,ls_stat=joint.detection.ls_choices(rss,threshold=ls_cut)
    ls_p=np.nan_to_num(ls[rows,(ls_k-1).clip(0)])
    positions=np.stack((ls_p,new_p),axis=1)
    counts=np.column_stack((ls_k,new_k))
    physical=compare_features(bank[1],a["signals"],positions,counts)
    shape=np.column_stack((old_u.max(1)-cut,ls_stat-ls_cut,s,
        np.where(original_k>=3,action,index)/len(consensus.ORDERS),counts/10.,
        physical.reshape(len(p),-1)))
    features=np.concatenate((x,shape),axis=1).astype(np.float32)
    if not np.isfinite(features).all():
        raise RuntimeError("nonfinite routing features")
    return features,positions,counts


def targets(a,p,k):
    tp=np.column_stack([pursuit.counts(p[:,j],k[:,j],a)[:,0] for j in range(2)])
    strict=np.zeros_like(tp)
    eligible=a["k"]==2
    if eligible.any():
        b={key:val[eligible] for key,val in a.items()}
        for j in range(2):
            strict[eligible,j]=pursuit.strict_event(p[eligible,j],k[eligible,j],b)
    return tp/k.clip(1),strict


def network(width):
    return nn.Sequential(nn.Linear(width,80),nn.LayerNorm(80),nn.SiLU(),
                         nn.Linear(80,48),nn.SiLU(),nn.Linear(48,4))


def train(out,models):
    seen=set()
    chunks=[]
    for i,spec in enumerate(TRAIN):
        a=pursuit.population(spec,TRAIN_SEED+i)
        joint.check_split(a,seen)
        x,p,k=produce(a,models)
        tp,strict=targets(a,p,k)
        chunks.append((x,k,tp,strict))
        print("train bank",spec["tag"],len(x),flush=True)
    x,k,tp,strict=[pursuit.to_gpu(np.concatenate(items)) for items in zip(*chunks)]
    mean=x.mean(0)
    scale=x.std(0).clamp_min(.001)
    model=network(x.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    z=(x-mean)/scale
    loss_log=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for ids in torch.randperm(len(x),device="cuda").split(128):
            prediction=model(z[ids])
            k_sample=k[ids]
            active=k_sample>0
            valid_strict=k_sample==2
            action_loss=F.binary_cross_entropy_with_logits(prediction[:,:2],tp[ids],reduction="none")
            strict_loss=F.binary_cross_entropy_with_logits(prediction[:,2:],strict[ids],reduction="none")
            loss=((action_loss*active).sum()/active.sum().clamp_min(1)
                  +.5*(strict_loss*valid_strict).sum()/valid_strict.sum().clamp_min(1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ids)
        scheduler.step()
        loss_log.append(float(total/len(x)))
    torch.save(dict(state=model.state_dict(),mean=mean,scale=scale),out/"router.pt")
    (out/"train_iq.txt").write_text(chr(10).join(sorted(seen)))
    (out/"training.json").write_text(json.dumps(dict(n=len(seen),epochs=EPOCHS,populations=TRAIN,
        seed=TRAIN_SEED,loss=loss_log,source_sha256=joint.data.digest(Path(__file__))),indent=2))


def choose(ordinary,strict,counts,cutoff):
    values=np.where(counts>0,(2*ordinary-joint.detection.RATIO)*counts,-1e6)
    score=values.max(1)
    both_pair=(counts==2).all(1,keepdims=True)
    which=(values+STRICT_BONUS*strict*both_pair).argmax(1)
    n=counts[np.arange(len(counts)),which]
    return which,np.where(score>cutoff,n,0),score


@torch.inference_mode()
def infer(router,features):
    model,d=router
    x=(pursuit.to_gpu(features)-d["mean"])/d["scale"]
    q=model(x).sigmoid().cpu().numpy()
    return q[:,:2],q[:,2:]


def evaluate(out,models,router):
    seen=set((out/"train_iq.txt").read_text().splitlines())
    cal,_,ls,rss=joint.load_archive("calibration_noise")
    cal_hashes=joint.check_split(cal,seen)
    x,_,k=produce(cal,models,(ls,rss))
    u,s=infer(router,x)
    _,_,values=choose(u,s,k,0.)
    calibration=joint.detection.cutoff(values)
    cut=calibration["cutoff"]
    np.savez_compressed(out/"calibration.npz",iq=cal_hashes,values=values,counts=k)
    (out/"cutoff.json").write_text(json.dumps(calibration,indent=2))
    summary={}
    for i,spec in enumerate(TEST):
        tag=spec["tag"]
        a=pursuit.population(spec,TEST_SEED+i)
        iq=joint.check_split(a,seen)
        x,p,k=produce(a,models)
        u,s=infer(router,x)
        choice,n,value=choose(u,s,k,cut)
        active=p[np.arange(len(p)),choice]
        coords=(p[:,0],p[:,1],active)
        counts=(k[:,0],k[:,1],n)
        events={}
        strict={}
        arrays=dict(iq=iq,truth=a["truth"],truth_count=a["k"],snr=a["snr"],
                    ordinary=u,strict_probability=s,choice=choice,presence_score=value)
        if tag=="fresh_pair":
            arrays["group"]=a["group"]
        for name,pos,count in zip(ARMS,coords,counts):
            events[name],strict[name]=pursuit.summarize(a,pos,count,tag)
            arrays.update({name+"_position":pos,name+"_count":count,name+"_counts":events[name]})
            if strict[name] is not None:
                arrays[name+"_strict"]=strict[name]
        by_group={}
        for label,mask in pursuit.groups(a,tag).items():
            by_group[label]={key:joint.detection.summarize(v[mask]) for key,v in events.items()}
            if tag=="fresh_pair":
                for name,array in strict.items():
                    by_group[label][name]["strict"]=int(array[mask].sum())
        if tag!="noise":
            by_group["interval"]={name:joint.paired(events["routed"],events[name]) for name in ARMS[:2]}
        np.savez_compressed(out/(tag+".npz"),**arrays)
        summary[tag]=by_group
        print(tag,by_group["all"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(results=summary,test_seed=TEST_SEED,
        router_sha256=joint.data.digest(out/"router.pt"),calibration=calibration,
        source_sha256=joint.data.digest(Path(__file__)),gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","score"))
    args=parser.parse_args()
    out=joint.base.AREA/"whole_output_readout_gpu_v1"
    torch.manual_seed(836552)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    models=load_models()
    if args.stage=="train":
        out.mkdir(exist_ok=False)
        train(out,models)
    else:
        d=torch.load(out/"router.pt",map_location="cuda",weights_only=True)
        model=network(len(d["mean"])).cuda().eval()
        model.load_state_dict(d["state"])
        evaluate(out,models,(model,d))


if __name__=="__main__":
    main()
