"""Score individual components with conditional residual evidence and test subset selection."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import factor_order as factor
from rerun.k2_initial_jump_20261202 import pursuit_readout as pursuit

joint = pursuit.joint
ORDERS = pursuit.ORDERS
TRAIN_SEED = 836548101
TEST_SEED = 836548201
TRAIN = [dict(pursuit.TRAIN[i], n=n) for i,n in enumerate((1024,2048,768,768,1536))]
TEST = pursuit.TEST
EPOCHS = 64
VARIANTS = ("whole", "subset")


def conditional_gain(gram, amplitude):
    """Profiled residual increase upon deleting one column of a full-rank design."""
    identity = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device).expand_as(gram)
    inverse, info = torch.linalg.solve_ex(gram, identity)
    diag = inverse.diagonal(dim1=-2,dim2=-1).real
    valid = (info==0)&torch.isfinite(diag).all(1)&(diag>0).all(1)
    valid &= (diag.amax(1) <= gram.diagonal(dim1=-2,dim2=-1).real.amax(1).reciprocal()*1e8)
    denom = torch.where(valid[:,None],diag,torch.ones_like(diag))
    return torch.where(valid[:,None],amplitude.abs().square()/denom,0.)


@torch.inference_mode()
def slot_features(solver, signals, candidates):
    result=[]
    for first in range(0,len(signals),32):
        region=slice(first,first+32)
        x=torch.as_tensor(signals[region],device="cuda",dtype=torch.complex128)
        raw=x.abs().square().sum(1).clamp_min(1e-16)
        block=np.zeros((len(x),len(ORDERS),10,8),np.float32)
        for col,k in enumerate(ORDERS):
            p=torch.as_tensor(candidates[region,col,:k],device=x.device,dtype=x.real.dtype)
            residual,gain=solver.evaluate(x,p)
            rss=residual.abs().square().sum(1).clamp_min(1e-16)
            atoms=solver.atoms(p)
            gram=atoms.mH@atoms
            delta=conditional_gain(gram,gain)
            db=(delta/rss[:,None]*(len(solver.t)-k)).log1p()
            correlation=(gram.abs()/len(solver.t)).clamp(0,1)
            off=correlation-torch.eye(k,device=x.device)
            magnitude=gain.abs()
            features=torch.stack((db,(delta/raw[:,None]).log1p(),
                (magnitude/(rss[:,None]/len(solver.t)).sqrt()).log1p(),
                magnitude/magnitude.amax(1,keepdim=True).clamp_min(1e-16),
                off.amax(2),off.square().sum(2).sqrt(),p[:,:,0]/32,p[:,:,1]/64),2)
            block[:,col,:k]=features.cpu().numpy()
        result.append(block)
    return np.concatenate(result)


def labels(a,p):
    tp,s=pursuit.targets(a,p)
    good=np.zeros(p.shape[:-1],dtype=np.float32)
    scale=np.array([64.,256.])
    for row,n in enumerate(a["k"]):
        if n==0:
            continue
        for col,k in enumerate(ORDERS):
            distance=np.linalg.norm((p[row,col,:k,None]-a["truth"][row,None,:n])/scale,axis=-1)
            i,j=linear_sum_assignment(distance)
            good[row,col,i]=distance[i,j]<.05
    np.testing.assert_array_equal(good.sum(2),np.rint(tp*ORDERS))
    return good,s


class Head(nn.Module):
    def __init__(self,cw,aw,sw):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(cw,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.count=nn.Linear(64,11)
        self.action=nn.Sequential(nn.Linear(64+aw,64),nn.LayerNorm(64),nn.SiLU())
        self.strict=nn.Linear(64,1)
        self.slot=nn.Sequential(nn.Linear(64+sw,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x,f,v):
        h=self.context(x)
        a=self.action(torch.cat((h[:,None].expand(-1,f.shape[1],-1),f),-1))
        logits=self.slot(torch.cat((a[:,:,None].expand(-1,-1,v.shape[2],-1),v),-1)).squeeze(-1)
        return logits,self.strict(a).squeeze(-1),self.count(h)


def tensors(arrays,normal=None):
    x,f,v=[pursuit.to_gpu(a) for a in arrays]
    if normal is None:
        active=torch.as_tensor(np.arange(10)<ORDERS[:,None],device="cuda")
        normal=[(a.mean(0),a.std(0).clamp_min(1e-3))
                for a in (x,f.flatten(0,1),v[:,active].flatten(0,1))]
    return [(a-center)/spread for a,(center,spread) in zip((x,f,v),normal)],normal


def prepare(models,a):
    x,f,p,_=pursuit.bank(*models,a)
    return x,f,slot_features(models[1],a["signals"],p),p


def train(out,models):
    seen=set()
    chunks=[]
    for i,spec in enumerate(TRAIN):
        a=pursuit.population(spec,TRAIN_SEED+i)
        joint.check_split(a,seen)
        x,f,v,p=prepare(models,a)
        q,s=labels(a,p)
        chunks.append((x,f,v,q,s,a["k"]))
        print("training population",spec["tag"],len(x),flush=True)
    x,f,v,q,s,k=[np.concatenate(a) for a in zip(*chunks)]
    (x,f,v),normal=tensors((x,f,v))
    q,s=pursuit.to_gpu(q),pursuit.to_gpu(s)
    order=torch.as_tensor(k,device="cuda")
    active=torch.as_tensor(np.arange(10)<ORDERS[:,None],device="cuda")
    pair=torch.as_tensor(ORDERS==2,device="cuda")
    net=Head(x.shape[-1],f.shape[-1],v.shape[-1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    loss_log=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(order),device="cuda").split(128):
            prob,strict,count=net(x[idx],f[idx],v[idx])
            loss=(F.binary_cross_entropy_with_logits(prob[:,active],q[idx][:,active])
                  +.5*F.binary_cross_entropy_with_logits(strict[:,pair],s[idx][:,pair])
                  +.5*F.cross_entropy(count,order[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        scheduler.step()
        loss_log.append(float(total/len(order)))
    torch.save(dict(state=net.state_dict(),normal=normal),out/"head.pt")
    (out/"train_iq.txt").write_text("\n".join(sorted(seen)))
    (out/"training.json").write_text(json.dumps(dict(n=len(seen),populations=TRAIN,
        train_seed=TRAIN_SEED,epoch=EPOCHS,loss=loss_log,source=joint.data.digest(Path(__file__))),indent=2))


def load(path):
    d=torch.load(path,map_location="cuda",weights_only=True)
    normal=d["normal"]
    head=Head(*(len(a[0]) for a in normal)).cuda().eval()
    head.load_state_dict(d["state"])
    return head,normal


def apply_policy(prob,strict,count,p,variant):
    """Enumerate score-ranked prefixes without pruning known close pairs."""
    n=len(prob)
    slots=np.arange(10)
    valid=slots<ORDERS[:,None]
    sizes=slots+1
    chosen_order=np.argsort(-np.where(valid,prob,-1.),axis=2,kind="stable")
    sorted_prob=np.take_along_axis(prob,chosen_order,axis=2)
    utility=2*sorted_prob.cumsum(2)-joint.detection.RATIO*sizes+factor.COUNT_WEIGHT*count[:,None,1:]
    eligible=(sizes==ORDERS[:,None])
    if variant=="subset":
        eligible |= (sizes>=3)&(sizes<ORDERS[:,None])
    utility=np.where(eligible,utility,-np.inf)
    pair=np.flatnonzero(ORDERS==2)
    best=(utility[:,pair,1]+factor.STRICT_WEIGHT*strict[:,pair]).argmax(1)
    max_pair=utility[:,pair,1].max(1)
    rows=np.arange(n)
    utility[:,pair,1]=-np.inf
    utility[rows,pair[best],1]=max_pair
    flat=utility.reshape(n,-1)
    index=flat.argmax(1)
    action=index//10
    size=index%10+1
    choice=chosen_order[rows,action]
    position=np.take_along_axis(p[rows,action],choice[:,:,None],axis=1)
    return position,size,flat[rows,index],action


@torch.inference_mode()
def predictions(model,x,f,v,p):
    head,normal=model
    inputs,_=tensors((x,f,v),normal)
    probability,strict,count=head(*inputs)
    items=(probability.sigmoid().cpu().numpy(),strict.sigmoid().cpu().numpy(),
           count.softmax(1).cpu().numpy(),p)
    return {name:apply_policy(*items,name) for name in VARIANTS}


def score(out,models,model):
    seen=set((out/"train_iq.txt").read_text().splitlines())
    a,_,_,rss=joint.load_archive("calibration_noise")
    joint.check_split(a,seen)
    cal=predictions(model,*prepare(models,a))
    cut={name:joint.detection.cutoff(v[2])["cutoff"] for name,v in cal.items()}
    cut["LS"]=joint.detection.cutoff(joint.detection.ls_choices(rss)[1])["cutoff"]
    # Freeze the historical pursuit readout and its independently calibrated cutoff.
    previous=joint.base.AREA/"pursuit_readout_gpu_v1"
    hist=json.loads((previous/"summary.json").read_text())
    assert joint.data.digest(previous/"pursuit.pt")==hist["checkpoints"]["pursuit"]
    old=pursuit.load_head(previous/"pursuit.pt")
    cut["previous"]=hist["cutoffs"]["pursuit"]
    (out/"cutoff.json").write_text(json.dumps(cut,indent=2))
    result={}
    for i,spec in enumerate(TEST):
        tag=spec["tag"]
        a=pursuit.population(spec,TEST_SEED+i)
        ids=joint.check_split(a,seen)
        x,f,v,p=prepare(models,a)
        new=predictions(model,x,f,v,p)
        old_scores=pursuit.utility(old,x,f,len(ORDERS))
        ii=old_scores.argmax(1)
        new["previous"]=(p[np.arange(len(p)),ii],ORDERS[ii],old_scores.max(1),ii)
        ls,rss=joint.fresh_ls(models[1],a["signals"])
        c,_=joint.detection.ls_choices(rss,threshold=cut["LS"])
        selected={"LS":(np.nan_to_num(ls[np.arange(len(c)),(c-1).clip(0)]),c)}
        arrays=dict(iq_sha=ids,truth=a["truth"],truth_count=a["k"],snr=a["snr"])
        if tag=="fresh_pair":
            arrays["group"]=a["group"]
        for key,(location,size,s,action) in new.items():
            selected[key]=(location,np.where(s>cut[key],size,0))
            arrays.update({key+"_score":s,key+"_size":size,key+"_action":action})
        matches={}
        strict={}
        for key,(location,count) in selected.items():
            matches[key],strict[key]=pursuit.summarize(a,location,count,tag)
            arrays.update({key+"_count":count,key+"_position":location,key+"_counts":matches[key]})
            if strict[key] is not None:
                arrays[key+"_strict"]=strict[key]
        report={}
        for label,m in pursuit.groups(a,tag).items():
            report[label]={key:joint.detection.summarize(v[m]) for key,v in matches.items()}
            if tag=="fresh_pair":
                for key,v in strict.items():
                    report[label][key]["strict"]=int(v[m].sum())
        if tag!="noise":
            report["interval"]={f"{key}_vs_LS":joint.paired(matches[key],matches["LS"])
                                for key in ("whole","subset","previous")}
            report["interval"]["subset_vs_whole"]=joint.paired(matches["subset"],matches["whole"])
        np.savez_compressed(out/(tag+".npz"),**arrays)
        result[tag]=report
        print(tag,report["all"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(results=result,cutoff=cut,test_seed=TEST_SEED,
        model_sha256=joint.data.digest(out/"head.pt"),source_sha256=joint.data.digest(Path(__file__)),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","score"))
    args=parser.parse_args()
    out=joint.base.AREA/"component_readout_gpu_v1"
    torch.manual_seed(836548)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    models=pursuit.control_models()
    if args.stage=="train":
        out.mkdir(exist_ok=False)
        train(out,models)
    else:
        score(out,models,load(out/"head.pt"))


if __name__=="__main__":
    main()
