"""Bounded localization utility with the original assignment and head losses.

This smooth acceptance kernel is not the exact set F1 objective. Its expected
utility favors posterior mass near an estimate rather than forcing every
distant assigned label toward its conditional mean. No test labels are inputs.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def location_cost(error,variant='bounded'):
    if variant=='huber':return F.smooth_l1_loss(error,torch.zeros_like(error))
    assert variant=='bounded'
    # Detection distance uses [64,256] and radius .05, while error uses [1,4].
    # Therefore its radius is .05*64=3.2. The prefactor matches the original
    # mean-over-two-coordinates SmoothL1 curvature at zero exactly.
    radius=3.2
    return (.25*radius**2*(-torch.expm1(-error.square().sum(-1)/radius**2))).mean()


def objective(outputs,valid,truth,k,variant='bounded'):
    terms=[];truth_numpy=truth.detach().cpu().numpy();numbers=k.cpu().tolist()
    for p,q,cardinality in outputs:
        branches=p.ndim==4
        if not branches:
            p1=p[:,None];q1=q[:,None];mask=valid[:,None]
        else:
            p1=p;q1=q
            mask=(torch.arange(10,device=p.device)[None]<torch.arange(1,11,device=p.device)[:,None])[None].expand(len(p),-1,-1)
        selected=q1.gather(-1,k[:,None,None,None].expand(*q1.shape[:3],1))[...,0]
        score=(q1*cardinality.softmax(-1)[:,None,None]).sum(-1).detach().cpu().numpy()
        cost=((p1.detach()[...,None,:]-truth[:,None,None]).abs()/p.new_tensor([1.,4.])).sum(-1).cpu().numpy()
        points=p1.detach().cpu().numpy();mask_np=mask.cpu().numpy()
        labels=np.zeros(tuple(selected.shape),np.float32)
        sample_ids=[];branch_ids=[];prediction_ids=[];target_ids=[]
        for i,number in enumerate(numbers):
            if not number:continue
            for b in range(p1.shape[1]):
                ids=np.flatnonzero(mask_np[i,b])
                row,col=linear_sum_assignment(cost[i,b,ids,:number]-.5*score[i,b,ids,None]);row=ids[row]
                error=(points[i,b,row]-truth_numpy[i,col])/np.array([64.,256.],np.float32)
                labels[i,b,row]=(np.linalg.norm(error,axis=-1)<.05)
                if not branches or b+1==number:
                    sample_ids.extend([i]*len(row));branch_ids.extend([b]*len(row))
                    prediction_ids.extend(row);target_ids.extend(col)
        labels_t=torch.as_tensor(labels,device=p.device,dtype=q.dtype)
        bce=(F.binary_cross_entropy(selected.clamp(1e-7,1-1e-7),labels_t,reduction='none')*mask).sum()/mask.sum().clamp_min(1)
        loc=p.sum()*0
        if sample_ids:
            si,bi,ri,ci=[torch.as_tensor(v,device=p.device) for v in (sample_ids,branch_ids,prediction_ids,target_ids)]
            loc=location_cost((p1[si,bi,ri]-truth[si,ci])/p.new_tensor([1.,4.]),variant)
        terms.append(2*bce+.2*F.cross_entropy(cardinality,k)+.25*loc)
    return torch.stack(terms).mean()
