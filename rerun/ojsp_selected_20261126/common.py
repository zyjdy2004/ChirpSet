"""Binding and inference for the user-selected coordinate-damped set network."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'rerun/multicomponent_f1'),str(ROOT/'rerun/gidlund_20261124'),str(ROOT/'rerun'),str(ROOT)]
from damped_count_model import DampedCountNet
from frft_set_model import observation_queries
from count_branch_decision import moments
from damped_count_experiment import sources as selected_sources
from pilot import dump, digest

SELECTED_SHA='009777ae33cb9d36e3c884c9f7322cb539e9359d5d06edfd5a7a89b1e3f465b6'
INITIAL_SHA='f442e1aa7ca29ce7ba93cc9b4af3a0c4869a380b80f8a2f581502d8303bffa44'


def load_selected(folder):
    path=folder/'model.pth';assert digest(path)==SELECTED_SHA
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['sources']==selected_sources()
    model=DampedCountNet('coordinate').cuda().eval();model.load_state_dict(ck['model'])
    assert sum(p.numel() for p in model.parameters())==421561
    return model


@torch.no_grad()
def infer(model, signals, batch=16):
    saved={k:[] for k in ('parameters','quality','cardinality','initial','base','valid')}
    for start in range(0,len(signals),batch):
        x=torch.as_tensor(signals[start:start+batch],device='cuda',dtype=torch.complex64)
        p,base,valid=observation_queries(x)
        parameters,quality,logits=model(x,p,base,valid)[-1]
        for n,v in zip(saved,(parameters,quality,logits.softmax(-1),p,base,valid)):
            saved[n].append(v.cpu().numpy())
    result={n:np.concatenate(v) for n,v in saved.items()}
    result['mu'],result['expected']=moments(result['quality'],result['cardinality'])
    return result
