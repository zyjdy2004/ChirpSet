"""Independently check support preservation and all reported quality strata."""
import json
from pathlib import Path

import numpy as np

from rerun.core_module_deletions_20261201 import score as detection
from rerun.k2_initial_jump_20261202 import data, score
from rerun.k2_initial_jump_20261202.whole_output_presence_audit import interval

AREA=Path(__file__).resolve().parents[2]/"TSP_review/k2_initial_jump_20261202"
OUT=AREA/"ls_presence_router_gpu_v1"


def strata(z,tag):
    snr=z["snr"]
    m={"all":np.ones(len(snr),dtype=bool)}
    if tag=="noise":
        return m
    m.update(low=snr<0,mid=(snr>=0)&(snr<10),high=snr>=10)
    if tag=="fresh_pair":
        for name,mask in tuple(m.items()):
            for g,group in enumerate(data.GROUP_NAMES):
                m[f"{name}/{group}"]=mask&(z["group"]==g)
    if tag=="imbalance":
        for name,mask in tuple(m.items()):
            m[f"{name}/K3plus"]=mask&(z["truth_count"]>=3)
    return m


def main():
    result=json.loads((OUT/"summary.json").read_text())
    parent=AREA/"whole_output_readout_gpu_v1"
    reference=json.loads((parent/"summary.json").read_text())
    assert reference["router_sha256"]==result["parent_router"]
    seen=set((parent/"train_iq.txt").read_text().splitlines())
    for tag in (*result["results"],"calibration"):
        with np.load(parent/(tag+".npz")) as z:
            seen.update(z["iq"])
    summary={}
    for tag,record in result["results"].items():
        with np.load(OUT/(tag+".npz")) as z:
            n=len(z["iq"])
            hashes=set(z["iq"])
            assert len(hashes)==n and seen.isdisjoint(hashes)
            seen.update(hashes)
            k=z["LS_count"]
            routed=z["routed_count"]
            branch=z["branch"]
            assert np.isin(branch,[-1,0,1]).all()
            np.testing.assert_array_equal(branch==-1,k==0)
            np.testing.assert_array_equal(k>0,routed>0)
            np.testing.assert_array_equal(k[branch!=1],routed[branch!=1])
            np.testing.assert_array_equal(z["LS_position"][branch!=1],z["routed_position"][branch!=1])
            groups=strata(z,tag)
            for key in ("LS","routed"):
                pred=z[key+"_position"]
                order=z[key+"_count"]
                matches=np.stack([detection.match(p[:j],t[:k]) for p,j,t,k
                                  in zip(pred,order,z["truth"],z["truth_count"])])
                np.testing.assert_array_equal(matches,z[key+"_counts"])
                exact=None
                if tag=="fresh_pair":
                    truth=z["truth"][:,:2]
                    _,tol=data.truth_labels(truth)
                    valid=order==2
                    exact=np.zeros(n,dtype=bool)
                    exact[valid]=score.strict_match(pred[valid,:2],truth[valid],tol[valid])["success"]
                    np.testing.assert_array_equal(exact,z[key+"_strict"])
                for name,mask in groups.items():
                    v=detection.summarize(matches[mask])
                    if exact is not None:
                        v["strict"]=int(exact[mask].sum())
                    assert v==record["groups"][name][key],(tag,name,key)
            if tag!="noise":
                np.testing.assert_allclose(interval(z["routed_counts"],z["LS_counts"]),
                                           record["groups"]["paired_F1_CI"],rtol=0.,atol=1e-14)
            runs=int((k>0).sum())
            lifted=int((branch==1).sum())
            assert runs==record["learned_runs"] and lifted==record["learned_chosen"]
            summary[tag]=dict(n=n,strata=len(groups),skipped=n-runs,adopted=lifted)
            if tag in ("imbalance","mixed"):
                by_order={}
                for order in np.unique(z["truth_count"]):
                    mask=z["truth_count"]==order
                    actual=z["routed_counts"][mask]
                    baseline=z["LS_counts"][mask]
                    by_order[str(order)]=dict(
                        n=int(mask.sum()),
                        LS=detection.summarize(baseline),
                        routed=detection.summarize(actual),
                        paired_F1_CI=interval(actual,baseline),
                    )
                summary[tag]["by_true_order"]=by_order
    (OUT/"audit.json").write_text(json.dumps(dict(groups=summary,identity_exact=True,
        presence_exact=True,matches_exact=True,intervals_exact=True),indent=2))
    print({tag:{k:v for k,v in values.items() if k!="by_true_order"}
           for tag,values in summary.items()})


if __name__=="__main__":
    main()
