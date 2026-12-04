"""Diagnose whether refinement or residual pursuit covers missing weak components."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import factor_order as factor, joint_order as joint
from rerun.k2_initial_jump_20261202.audit_joint_order import best_possible_f1


@torch.inference_mode()
def proposals(solver,x,p):
    polished=np.zeros_like(p,dtype=np.float64)
    continued=np.zeros_like(polished)
    for i in range(0,len(x),32):
        sub=slice(i,i+32)
        iq=torch.from_numpy(x[sub]).cuda()
        previous=None
        for k in range(1,11):
            start=torch.as_tensor(p[sub,k-1,:k],device=iq.device,dtype=torch.float64)
            q,_,residual,_=solver.fit(iq,start,iterations=8)
            polished[sub,k-1,:k]=q.cpu().numpy()
            if previous is None:
                r,err=q,residual
            else:
                position,_=solver.coarse(previous[1])
                seed=torch.cat((previous[0],position[:,None]),1)
                r,_,err,_=solver.fit(iq,seed,iterations=8)
            continued[sub,k-1,:k]=r.cpu().numpy()
            replace=err.abs().square().sum(1)<residual.abs().square().sum(1)
            previous=(torch.where(replace[:,None,None],r,q),
                      torch.where(replace[:,None],err,residual))
    return polished,continued


def main():
    parent=joint.base.AREA/"factor_order_gpu_v1"
    out=joint.base.AREA/"imbalance_coverage_gpu_v1"
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    a=joint.noise_or_signal(factor.TEST[1],factor.TEST_SEED+1)
    with np.load(parent/"imbalance.npz") as z:
        np.testing.assert_array_equal(joint.iq_hashes(a["signals"]),z["iq_sha"])
        ls=z["LS_counts"]
        neural=z["joint_counts"]
        pair=z["refined_pair"]
    compact,_=joint.load_model()
    p=joint.forward(compact,a["signals"])["parameters"]
    polished,continued=proposals(joint.DetectionLS(),a["signals"],p)
    def matches(positions):
        tp=[]
        for index in range(10):
            counts=joint.detection.count_rows(positions,np.full(len(ls),index+1),a["truth"],a["k"])
            tp.append(counts[:,0])
        return np.column_stack(tp)
    base_tp,_=joint.labels(a,p,pair)
    base_tp*=joint.ORDERS
    pt,ct=matches(polished),matches(continued)
    rows={}
    for key,mask in (("all",a["snr"]==a["snr"]),("high",a["snr"]>=10),("low",a["snr"]<0)):
        count=a["k"][mask]
        rows[key]=dict(n=int(mask.sum()),LS_f1=joint.detection.summarize(ls[mask])["f1"],
            previous_deployed_f1=joint.detection.summarize(neural[mask])["f1"],
            original_oracle=best_possible_f1(base_tp[mask],count),
            union_polished_oracle=best_possible_f1(np.c_[base_tp[mask],pt[mask]],count,
                                                  np.r_[joint.ORDERS,np.arange(1,11)]),
            union_pursuit_oracle=best_possible_f1(np.c_[base_tp[mask],ct[mask]],count,
                                                 np.r_[joint.ORDERS,np.arange(1,11)]),
            union_both_oracle=best_possible_f1(np.c_[base_tp[mask],pt[mask],ct[mask]],count,
                                               np.r_[joint.ORDERS,np.arange(1,11),np.arange(1,11)]))
    np.savez_compressed(out/"records.npz",base_tp=base_tp,polished_tp=pt,pursuit_tp=ct,
                        truth_count=a["k"],snr=a["snr"],ls=ls,neural=neural)
    (out/"summary.json").write_text(json.dumps(dict(groups=rows,scope="reused imbalance development diagnostic",
        source_sha256=joint.data.digest(Path(__file__)),gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))
    print(rows,flush=True)


if __name__=="__main__":
    main()
