"""Factor predicted component count from the choice between two K=2 coordinate sets."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import joint_order as joint

TRAIN_SEED = 836543001
TEST_SEED = 836544001
EPOCHS = 64
# Fixed weights in the decision utility, in units of twice the expected TP.
COUNT_WEIGHT = 0.40
STRICT_WEIGHT = 0.30
TRAIN = (
    dict(tag="mixed", n=6144, k=[2,10], snr=[-15,30]),
    dict(tag="single", n=3072, k=1, snr=[-15,30]),
    dict(tag="imbalance", n=4096, k=[1,10], snr=[-15,30], amp=[.1,1.]),
    dict(tag="noise", n=2048, k=0),
)
TEST = (
    dict(tag="mixed", n=512, k=[2,10], snr=[-15,30]),
    dict(tag="imbalance", n=512, k=[1,10], snr=[-15,30], amp=[.1,1.]),
    dict(tag="noise", n=512, k=0),
)


def close_population(n,seed):
    record,_=joint.data.generate(n,seed)
    truth=np.zeros((n,10,2))
    truth[:,:2]=record["truth"]
    return dict(signals=record["signals"],truth=truth,k=record["k"],
                snr=record["snr"],group=record["group"])


class OrderHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,96),nn.SiLU(),nn.Linear(96,24))

    def forward(self,x):
        raw=self.shared(x)
        return raw[:,:11],raw[:,11:13],raw[:,13:]


@torch.inference_mode()
def predict(compact,solver,pairnet,a):
    z=joint.forward(compact,a["signals"])
    x,p=joint.encode_bank(pairnet,solver,a["signals"],z["parameters"],z["mu"])
    return z,x,p


def fit(out,compact,solver,pairnet,seen):
    data=[joint.noise_or_signal(spec,TRAIN_SEED+i) for i,spec in enumerate(TRAIN)]
    data.append(close_population(6144,TRAIN_SEED+len(TRAIN)))
    inputs,tp,strict,classes=[],[],[],[]
    for a in data:
        joint.check_split(a,seen)
        z,x,p=predict(compact,solver,pairnet,a)
        t,s=joint.labels(a,z["parameters"],p)
        inputs.append(x)
        tp.append(t)
        strict.append(s)
        classes.append(a["k"])
        print("training features",len(x),flush=True)
    x,t,s=(torch.tensor(np.concatenate(v),device="cuda",dtype=torch.float32) for v in (inputs,tp,strict))
    k=torch.tensor(np.concatenate(classes),device="cuda")
    center=x.mean(0)
    scale=x.std(0).clamp_min(.001)
    net=OrderHead(x.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    x=(x-center)/scale
    history=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(x),device="cuda").split(128):
            ordinary,precise,count=net(x[idx])
            loss=(F.binary_cross_entropy_with_logits(ordinary,t[idx])
                  +.5*F.cross_entropy(count,k[idx])
                  +.5*F.binary_cross_entropy_with_logits(precise,s[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        rate.step()
        history.append(float(total/len(x)))
    torch.save(dict(head=net.state_dict(),center=center,scale=scale),out/"final.pt")
    (out/"training.json").write_text(json.dumps(dict(epochs=EPOCHS,n=len(x),loss=history,
        train_seed=TRAIN_SEED,populations=TRAIN,close_population=6144,source=joint.data.digest(Path(__file__))),indent=2))
    return net.eval(),center,scale


@torch.inference_mode()
def decision_inputs(model,X):
    net,center,scale=model
    ordinary,strict,count=net((torch.from_numpy(X).cuda()-center)/scale)
    expected=ordinary.sigmoid().cpu().numpy()*joint.ORDERS
    posterior=count.softmax(1).cpu().numpy()
    precise=strict.sigmoid().cpu().numpy()
    adjusted=expected+.5*COUNT_WEIGHT*posterior[:,joint.ORDERS]
    # Strict quality ranks the two coordinate actions only when ordinary quality
    # is comparable. Keep the best ordinary order-2 utility for count selection.
    pair_index=[1,10]
    pair_values=adjusted[:,pair_index]
    winner=(pair_values+.5*STRICT_WEIGHT*precise).argmax(1)
    # Mark the other K2 action as dominated. Values remain finite for auditing.
    best=pair_values.max(1)
    adjusted[:,pair_index]=-1.
    adjusted[np.arange(len(X)),np.asarray(pair_index)[winner]]=best
    return adjusted,expected,precise,posterior


def main():
    out=joint.base.AREA/"factor_order_gpu_v1"
    out.mkdir(exist_ok=False)
    torch.manual_seed(2612120)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    solver=joint.DetectionLS()
    parent=joint.base.AREA/"demod_set_gpu_v1/final.pt"
    if joint.data.digest(parent)!=joint.PARENT or joint.data.digest(
        joint.RESULTS/"core_improve_20261201/heads_realloc/selected_state.pth")!=joint.COMPACT:
        raise ValueError("checkpoint identity")
    pairnet=joint.base.PairNet().eval()
    pairnet.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True))
    compact,_=joint.load_model()
    seen=set()
    model=fit(out,compact,solver,pairnet,seen)
    a,z,_,rss=joint.load_archive("calibration_noise")
    features,_=joint.encode_bank(pairnet,solver,a["signals"],z["parameters"],z["mu"])
    adjusted,*_=decision_inputs(model,features)
    cuts={k:joint.detection.cutoff(v)["cutoff"] for k,v in dict(
        joint=joint.decision(adjusted,0.)[1],compact=joint.detection.decide(z["mu"])[1],
        LS=joint.detection.ls_choices(rss)[1]).items()}
    (out/"cutoffs.json").write_text(json.dumps(cuts,indent=2))
    tests=[(s["tag"],joint.noise_or_signal(s,TEST_SEED+i)) for i,s in enumerate(TEST)]
    tests.append(("fresh_pair",close_population(1024,TEST_SEED+len(TEST))))
    report={}
    for tag,a in tests:
        ids=joint.check_split(a,seen)
        z,x,p=predict(compact,solver,pairnet,a)
        ls,rss=joint.fresh_ls(solver,a["signals"])
        adjusted,ordinary,strict,count=decision_inputs(model,x)
        metrics,arrays=joint.metrics(a,z,ls,rss,p,adjusted,cuts,tag if tag=="fresh_pair" else None)
        np.savez_compressed(out/(tag+".npz"),**arrays,iq_sha=ids,ordinary=ordinary,
                            strict=strict,count_posterior=count,truth_count=a["k"],snr=a["snr"])
        report[tag]=metrics
        print(tag,metrics["joint"],metrics["LS"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(
        results=report,test_seed=TEST_SEED,cutoffs=cuts,weights=[COUNT_WEIGHT,STRICT_WEIGHT],
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],checkpoint=joint.data.digest(out/"final.pt")),
        indent=2))


if __name__=="__main__":
    main()
