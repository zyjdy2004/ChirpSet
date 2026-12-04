"""Matched controls for cross-family localization evidence on new observations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import component_readout as component

pursuit=component.pursuit
joint=component.joint
ORDERS=component.ORDERS
TRAIN_SEED=836550101
TEST_SEED=836550201
TRAIN=[dict(s,n=n) for s,n in zip(pursuit.TRAIN,(768,2048,384,384,512))]
TEST=[dict(s,n=n) for s,n in zip(pursuit.TEST,(1024,512,512,512))]
ARMS=("control","consensus")
EPOCHS=48


def agreement(candidates):
    """Per-slot soft location support across orders in both candidate families."""
    active=np.arange(10)<ORDERS[:,None]
    delta=(candidates[:,:,:,None,None,:]-candidates[:,None,None,:,:,:])/[64.,256.]
    distance=np.where(active[None,None,None,:,:],np.square(delta).sum(-1),np.inf).min(-1)
    soft=np.exp(-.5*distance/.025**2)
    compact=soft[:,:,:,:10]
    residual=soft[:,:,:,11:]
    compact_peak=compact.max(-1)
    residual_peak=residual.max(-1)
    support=np.stack((compact.mean(-1),residual.mean(-1),
                      np.minimum(compact_peak,residual_peak),compact_peak,residual_peak),axis=-1)
    return np.where(active[None,:,:,None],support,0.).astype(np.float32)


def feature_view(slot,support,name):
    return np.concatenate((slot,support if name=="consensus" else np.zeros_like(support)),axis=-1)


def prepare(models,a):
    x,f,v,p=component.prepare(models,a)
    support=np.concatenate([agreement(p[i:i+32]) for i in range(0,len(p),32)])
    return x,f,v,p,support


def fit_one(x,f,v,q,s,k,expected,path):
    (x,f,v),normal=component.tensors((x,f,v))
    q,s,expected=map(pursuit.to_gpu,(q,s,expected))
    order=torch.as_tensor(k,device="cuda")
    active=torch.as_tensor(np.arange(10)<ORDERS[:,None],device="cuda")
    pair=torch.as_tensor(ORDERS==2,device="cuda")
    torch.manual_seed(836550)
    net=component.Head(x.shape[-1],f.shape[-1],v.shape[-1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    history=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(order),device="cuda").split(128):
            logits,strict,count=net(x[idx],f[idx],v[idx])
            estimate=(logits.sigmoid()*active).sum(-1)/active.sum(-1)
            loss=(F.binary_cross_entropy_with_logits(logits[:,active],q[idx][:,active])
                  +.5*F.binary_cross_entropy(estimate,expected[idx])
                  +.5*F.binary_cross_entropy_with_logits(strict[:,pair],s[idx][:,pair])
                  +.5*F.cross_entropy(count,order[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        scheduler.step()
        history.append(float(total/len(order)))
    torch.save(dict(state=net.state_dict(),normal=normal),path)
    return history


def train(out,models):
    seen=set()
    chunks=[]
    for i,spec in enumerate(TRAIN):
        a=pursuit.population(spec,TRAIN_SEED+i)
        joint.check_split(a,seen)
        x,f,v,p,w=prepare(models,a)
        labels,strict=component.labels(a,p)
        chunks.append((x,f,v,w,labels,strict,a["k"]))
        print("features",spec["tag"],len(x),flush=True)
    x,f,v,w,q,s,k=[np.concatenate(z) for z in zip(*chunks)]
    expected=q.sum(-1)/ORDERS
    logs={name:fit_one(x,f,feature_view(v,w,name),q,s,k,expected,out/(name+".pt")) for name in ARMS}
    (out/"train_iq.txt").write_text(chr(10).join(sorted(seen)))
    (out/"training.json").write_text(json.dumps(dict(n=len(seen),seed=TRAIN_SEED,epochs=EPOCHS,
        populations=TRAIN,loss=logs,source_sha256=joint.data.digest(Path(__file__))),indent=2))


def frozen_control():
    path=joint.base.AREA/"pursuit_readout_gpu_v1"
    saved=json.loads((path/"summary.json").read_text())
    weight=path/"pursuit.pt"
    assert joint.data.digest(weight)==saved["checkpoints"]["pursuit"]
    return pursuit.load_head(weight),saved["cutoffs"]["pursuit"],saved["cutoffs"]["LS"]


def protect(emits,original_k,original_p,proposal_k,proposal_p):
    """Use one fixed presence gate and keep the frozen readout's low-order output."""
    change=emits&(original_k>=3)
    count=np.where(emits,np.where(change,proposal_k,original_k),0)
    position=np.where(change[:,None,None],proposal_p,original_p)
    return position,count


def evaluate(out,models,heads):
    old,cut,ls_cut=frozen_control()
    seen=set((out/"train_iq.txt").read_text().splitlines())
    report={}
    for i,spec in enumerate(TEST):
        tag=spec["tag"]
        a=pursuit.population(spec,TEST_SEED+i)
        iq=joint.check_split(a,seen)
        x,f,v,p,w=prepare(models,a)
        old_u=pursuit.utility(old,x,f,len(ORDERS))
        old_i=old_u.argmax(1)
        rows=np.arange(len(p))
        original_p=p[rows,old_i]
        original_k=ORDERS[old_i]
        emits=old_u.max(1)>cut
        selected={"previous":(original_p,np.where(emits,original_k,0))}
        arrays=dict(iq=iq,truth=a["truth"],truth_count=a["k"],snr=a["snr"])
        if tag=="fresh_pair":
            arrays["group"]=a["group"]
        for name in ARMS:
            features=feature_view(v,w,name)
            loc,size,_,chosen=component.predictions(heads[name],x,f,features,p)["whole"]
            selected[name]=protect(emits,original_k,original_p,size,loc)
            arrays[name+"_action"]=chosen
            arrays[name+"_proposed_count"]=size
        ls,rss=joint.fresh_ls(models[1],a["signals"])
        count,_=joint.detection.ls_choices(rss,threshold=ls_cut)
        selected["LS"]=(np.nan_to_num(ls[rows,(count-1).clip(0)]),count)
        events={}
        strict={}
        for name,(pos,n) in selected.items():
            events[name],strict[name]=pursuit.summarize(a,pos,n,tag)
            arrays.update({name+"_position":pos,name+"_count":n,name+"_counts":events[name]})
            if strict[name] is not None:
                arrays[name+"_strict"]=strict[name]
        groups={}
        for label,m in pursuit.groups(a,tag).items():
            groups[label]={key:joint.detection.summarize(v[m]) for key,v in events.items()}
            if tag=="fresh_pair":
                for name,flags in strict.items():
                    groups[label][name]["strict"]=int(flags[m].sum())
        if tag!="noise":
            groups["interval"]={f"consensus_vs_{key}":joint.paired(events["consensus"],events[key])
                                for key in ("control","previous","LS")}
        np.savez_compressed(out/(tag+".npz"),**arrays)
        report[tag]=groups
        print(tag,groups["all"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(results=report,test_seed=TEST_SEED,
        thresholds={"previous":cut,"LS":ls_cut},gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        checkpoints={k:joint.data.digest(out/(k+".pt")) for k in ARMS},
        source_sha256=joint.data.digest(Path(__file__))),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","score"))
    args=parser.parse_args()
    out=joint.base.AREA/"consensus_readout_gpu_v1"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    models=pursuit.control_models()
    if args.stage=="train":
        out.mkdir(exist_ok=False)
        train(out,models)
    else:
        heads={name:component.load(out/(name+".pt")) for name in ARMS}
        evaluate(out,models,heads)


if __name__=="__main__":
    main()
