"""Decompose the effect of adding detections and routing already detected signals."""
import json
from pathlib import Path

import numpy as np

from rerun.core_module_deletions_20261201 import score as detection

OUT=Path(__file__).resolve().parents[2]/"TSP_review/k2_initial_jump_20261202/whole_output_readout_gpu_v1"


def interval(a,b):
    n=len(a)
    rng=np.random.default_rng(2612119)
    draws=rng.integers(n,size=(2000,n))
    def f1(counts):
        totals=counts[draws].sum(1)
        tp,fp,fn=totals.T
        return 2*tp/(2*tp+fp+fn)
    return np.percentile(f1(a)-f1(b),[2.5,97.5]).tolist()


def audit(path):
    with np.load(path) as z:
        baseline=z["LS_counts"]
        routed=z["routed_counts"]
        detected=z["LS_count"]>0
        emitted=z["routed_count"]>0
        which=z["choice"]
        groups={"new_detection":emitted&~detected,
                "both_active_learned":emitted&detected&(which==1),
                "both_active_LS":emitted&detected&(which==0),
                "suppressed_LS":detected&~emitted,
                "neither":~detected&~emitted}
        assert np.stack(tuple(groups.values())).sum()==len(baseline)
        decomposition={}
        for name,m in groups.items():
            values=routed[m].sum(0)
            delta=(routed[m]-baseline[m]).sum(0)
            counts=z["routed_count"][m]
            estimation=(z["ordinary"][m,which[m]]*counts).sum()
            denominator=counts.sum()
            decomposition[name]=dict(n=int(m.sum()),delta_TP_FP_FN=delta.astype(int).tolist(),
                empirical_precision=float(values[0]/denominator) if denominator else None,
                predicted_precision=float(estimation/denominator) if denominator else None)
        # For disagreements in presence, keep the original LS decision.
        both=detected&emitted
        fixed=np.where(both[:,None],routed,baseline)
        fixed_stats=detection.summarize(fixed)
        if path.stem!="noise":
            fixed_stats["paired_F1_CI_vs_LS"]=interval(fixed,baseline)
        if path.stem=="fresh_pair":
            fixed_stats["strict"]=int(np.where(both,z["routed_strict"],z["LS_strict"]).sum())
        return dict(decomposition=decomposition,LS_presence_ablation=fixed_stats)


def main():
    groups={tag:audit(OUT/(tag+".npz")) for tag in ("imbalance","mixed","fresh_pair","noise")}
    report=dict(groups=groups,scope="reused development scores; ablation only, no policy selection")
    (OUT/"presence_audit.json").write_text(json.dumps(report,indent=2))
    print({k:(v["LS_presence_ablation"]["f1"],v["decomposition"]["new_detection"])
           for k,v in groups.items()})


if __name__=="__main__":
    main()
