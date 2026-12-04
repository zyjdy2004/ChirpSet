"""Train a router on paired utility differences relative to iterative LS."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import ls_presence_router as presence

whole=presence.whole
joint=presence.joint
pursuit=presence.pursuit
TRAIN_SEED=836558101
TEST_SEED=836558201
EPOCHS=64
K3=[dict(tag="K3_balanced",n=384,k=3,snr=[-15,30]),
    dict(tag="K3_imbalance",n=384,k=3,snr=[-15,30],amp=[.1,1.])]
TRAIN=[dict(s,n=n) for s,n in zip(whole.TRAIN,(512,512,256,0)) if n]+K3
TEST=whole.TEST+K3
ARMS=("LS","earlier","paired")


def net(width):
    return nn.Sequential(nn.Linear(width,80),nn.LayerNorm(80),nn.SiLU(),
                         nn.Linear(80,48),nn.SiLU(),nn.Linear(48,2))


def reference(a,models):
    ls,rss=joint.fresh_ls(models[0][1],a["signals"])
    count,_=joint.detection.ls_choices(rss,threshold=models[-1])
    selected=np.nan_to_num(ls[np.arange(len(count)),(count-1).clip(0)])
    return ls,rss,selected,count


def active_outputs(a,models,ls,rss,n):
    idx=np.flatnonzero(n)
    sub={key:v[idx] for key,v in a.items()}
    if len(idx)==0:
        raise ValueError("No active LS records in model-evaluation batch")
    f,p,k=whole.produce(sub,models,archive_ls=(ls[idx],rss[idx]))
    np.testing.assert_array_equal(n[idx],k[:,0])
    return idx,sub,f,p,k


def label_difference(a,p,k):
    frac,strict=whole.targets(a,p,k)
    tp=frac*k
    return np.column_stack((tp[:,1]-tp[:,0],strict[:,1]-strict[:,0]))


def train(out,models):
    seen=set()
    chunks=[]
    for i,spec in enumerate(TRAIN):
        a=pursuit.population(spec,TRAIN_SEED+i)
        joint.check_split(a,seen)
        ls,rss,_,n=reference(a,models)
        _,sub,f,p,k=active_outputs(a,models,ls,rss,n)
        y=label_difference(sub,p,k)
        valid=k[:,1]>0
        chunks.append((f[valid],y[valid],(k[valid]==2).all(1)))
        print("train population",spec["tag"],int(valid.sum()),flush=True)
    features,targets,pairs=[np.concatenate(v) for v in zip(*chunks)]
    np.savez_compressed(out/"training_features.npz",features=features,targets=targets,pairs=pairs)
    X,Y,pair=map(pursuit.to_gpu,(features,targets,pairs))
    mean=X.mean(0)
    scale=X.std(0).clamp_min(.001)
    X=(X-mean)/scale
    model=net(X.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    loss_history=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(X),device="cuda").split(128):
            y=model(X[idx])
            diff=F.mse_loss(y[:,0],Y[idx,0])
            strict=(pair[idx]*(y[:,1]-Y[idx,1]).square()).sum()/pair[idx].sum().clamp_min(1.)
            loss=diff+.5*strict
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        scheduler.step()
        loss_history.append(float(total/len(X)))
    torch.save(dict(state=model.state_dict(),mean=mean,scale=scale),out/"paired.pt")
    (out/"train_iq.txt").write_text(chr(10).join(sorted(seen)))
    (out/"training.json").write_text(json.dumps(dict(n=len(seen),n_both=len(X),seed=TRAIN_SEED,
        epochs=EPOCHS,populations=TRAIN,loss=loss_history,source_sha256=joint.data.digest(Path(__file__))),indent=2))


@torch.inference_mode()
def benefit(model,state,features,k):
    x=(pursuit.to_gpu(features)-state["mean"])/state["scale"]
    delta=model(x).cpu().numpy()
    q=2*delta[:,0]-joint.detection.RATIO*(k[:,1]-k[:,0])
    q+=whole.STRICT_BONUS*delta[:,1]*(k==2).all(1)
    return q


def evaluate(out,models):
    area=joint.base.AREA
    previous=area/"whole_output_readout_gpu_v1"
    meta=json.loads((previous/"summary.json").read_text())
    old_path=previous/"router.pt"
    assert joint.data.digest(old_path)==meta["router_sha256"]
    old_state=torch.load(old_path,map_location="cuda",weights_only=True)
    old=whole.network(len(old_state["mean"])).cuda().eval()
    old.load_state_dict(old_state["state"])
    state=torch.load(out/"paired.pt",map_location="cuda",weights_only=True)
    new=net(len(state["mean"])).cuda().eval()
    new.load_state_dict(state["state"])
    seen=set((out/"train_iq.txt").read_text().splitlines())
    seen.update((previous/"train_iq.txt").read_text().splitlines())
    for spec in presence.TEST:
        with np.load(area/"ls_presence_router_gpu_v1"/(spec["tag"]+".npz")) as z:
            seen.update(z["iq"])
    result={}
    for i,spec in enumerate(TEST):
        tag=spec["tag"]
        a=pursuit.population(spec,TEST_SEED+i)
        iq=joint.check_split(a,seen)
        ls,rss,p,n=reference(a,models)
        if np.any(n):
            idx,_,features,candidates,counts=active_outputs(a,models,ls,rss,n)
            quality,strict=whole.infer((old,old_state),features)
            earlier,earlier_n,_=whole.choose(quality,strict,counts,meta["calibration"]["cutoff"])
            earlier_uses=(earlier==1)&(earlier_n>0)
            diff=benefit(new,state,features,counts)
            paired_uses=(counts[:,1]>0)&(diff>0)
        else:
            idx=np.empty(0,dtype=int)
            diff=np.empty(0)
            earlier_uses=paired_uses=np.empty(0,dtype=bool)
            candidates=np.empty((0,2,10,2))
            counts=np.empty((0,2),dtype=int)
        arrays=dict(iq=iq,truth=a["truth"],truth_count=a["k"],snr=a["snr"],
                    active_index=idx,utility_delta=diff)
        if tag=="fresh_pair":
            arrays["group"]=a["group"]
        events={}
        strict_hits={}
        protected=np.zeros(len(n),bool)
        for name,adopt in zip(ARMS,(protected,np.isin(np.arange(len(n)),idx[earlier_uses]),
                                    np.isin(np.arange(len(n)),idx[paired_uses]))):
            pos,order=p.copy(),n.copy()
            selected=adopt[idx]
            pos[idx[selected]]=candidates[selected,1]
            order[idx[selected]]=counts[selected,1]
            assert np.array_equal(order>0,n>0)
            events[name],strict_hits[name]=pursuit.summarize(a,pos,order,tag)
            arrays.update({name+"_position":pos,name+"_count":order,name+"_counts":events[name],
                           name+"_learned":adopt})
            if strict_hits[name] is not None:
                arrays[name+"_strict"]=strict_hits[name]
        groups={}
        for label,m in pursuit.groups(a,tag).items():
            groups[label]={key:joint.detection.summarize(v[m]) for key,v in events.items()}
            if tag=="fresh_pair":
                for name,flags in strict_hits.items():
                    groups[label][name]["strict"]=int(flags[m].sum())
        if tag!="noise":
            groups["interval"]={base:joint.paired(events["paired"],events[base]) for base in ARMS[:2]}
        result[tag]=groups
        np.savez_compressed(out/(tag+".npz"),**arrays)
        print(tag,groups["all"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(results=result,test_seed=TEST_SEED,
        checkpoint=joint.data.digest(out/"paired.pt"),parent=meta["router_sha256"],
        source_sha256=joint.data.digest(Path(__file__)),gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","score"))
    args=parser.parse_args()
    out=joint.base.AREA/"paired_benefit_router_gpu_v1"
    torch.manual_seed(836558)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    models=whole.load_models()
    if args.stage=="train":
        out.mkdir(exist_ok=False)
        train(out,models)
    else:
        evaluate(out,models)


if __name__=="__main__":
    main()
