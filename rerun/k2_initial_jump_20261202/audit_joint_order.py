"""Audit saved joint-order actions and measure candidate-set limits."""
import json

import numpy as np

from rerun.k2_initial_jump_20261202.joint_order import (
    CONFIG, ORDERS, PAIR, base, data, decision, detection, labels, load_archive, paired)


def best_possible_f1(tp, truth_count, candidate_orders=ORDERS):
    """Maximize pooled F1 over offered actions, including the empty set."""
    tp=np.column_stack((np.zeros(len(tp)),tp))
    count=np.r_[0,candidate_orders]
    ratio=0.
    hits=np.sum(truth_count)
    rows=np.arange(len(tp))
    for _ in range(50):
        action=(2*tp-ratio*count).argmax(1)
        value=2*tp[rows,action].sum()/(hits+count[action].sum())
        if abs(ratio-value)<1e-12:
            return float(value)
        ratio=value
    raise RuntimeError("fractional search did not converge")


def main():
    out=base.AREA/"joint_order_gpu_v1"
    calibration=json.loads((out/"cutoffs.json").read_text())
    report={}
    for name in ("archive","fresh"):
        directory=out/name
        if not (directory/"summary.json").exists():
            continue
        state=json.loads((directory/"summary.json").read_text())
        assert state["cutoffs"]==calibration and state["protocol_sha256"]==data.digest(CONFIG)
        assert state["model_sha256"]==data.digest(out/"final.pt")
        result=state["results"]
        checked,total_binary,oracles={},0,{}
        for tag,cells in result.items():
            with np.load(directory/(tag+".npz"),allow_pickle=False) as z:
                actions,_=decision(z["expected_tp"],calibration["joint"])
                np.testing.assert_array_equal(actions,z["joint_action"])
                for key in ("joint","compact","LS"):
                    row=z[key+"_counts"]
                    for field,value in detection.summarize(row).items():
                        assert cells[key][field]==value
                    if "strict" in cells[key]:
                        event=z[key+"_strict"]
                        assert cells[key]["strict"]==int(event.sum())
                        total_binary+=len(event)
                if "f1_delta_95ci" in cells:
                    assert np.allclose(paired(z["joint_counts"],z["LS_counts"]),
                                       cells["f1_delta_95ci"],rtol=0,atol=1e-13)
                checked[tag]=len(actions)
                if name=="archive" and tag!="test_noise":
                    paper=PAIR/(tag+".npz")
                    a,p,_,_=load_archive(tag,paper if paper.is_file() else None)
                    tp,strict=labels(a,p["parameters"],z["refined_pair"])
                    oracle=dict(f1=best_possible_f1(tp*ORDERS,a["k"]))
                    if paper.is_file():
                        ax,gap=tag.split("_")[:2]
                        tol=np.broadcast_to([min(.5,float(gap)/3) if ax=="f" else .5,
                                             min(2.,float(gap)/3) if ax=="g" else 2.],(len(tp),2))
                        possible=[]
                        for candidate in (p["parameters"][:,1,:2],z["refined_pair"]):
                            possible.append(base.score.strict_match(candidate,a["truth"][:,:2],tol)["success"])
                        oracle["strict"]=int(np.any(possible,axis=0).sum())
                        assert oracle["strict"]>=cells["joint"]["strict"]
                    assert oracle["f1"]+1e-10>=cells["joint"]["f1"]
                    oracles[tag]=oracle
        report[name]=dict(records=sum(checked.values()),groups=len(checked),strict_events=total_binary,
                          all_decisions_and_scores_match=True,oracle=oracles)
    (out/"audit.json").write_text(json.dumps(report,indent=2))
    print({k:(v["groups"],v["records"]) for k,v in report.items()})


if __name__=="__main__":
    main()
