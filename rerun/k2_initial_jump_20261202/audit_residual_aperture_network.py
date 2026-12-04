"""Recompute the direct network's calibration, matching and timing from saved data."""
import json
from pathlib import Path

import numpy as np

from rerun.k2_initial_jump_20261202.audit_ls_presence_router import (
    AREA, data, detection, interval, score, strata,
)


OUT = AREA / "residual_aperture_network_gpu_v1"
ARMS = ("LS", "network")


def include(seen, hashes):
    own = set(hashes)
    assert len(own) == len(hashes) and seen.isdisjoint(own)
    seen.update(own)


def previous():
    identity = set()
    for name in ("whole_output_readout_gpu_v1", "ls_presence_router_gpu_v1",
                 "paired_benefit_router_gpu_v1", "ls_strength_gate_gpu_v1"):
        folder = AREA / name
        train = folder / "train_iq.txt"
        if train.exists():
            identity.update(train.read_text().splitlines())
        for file in folder.glob("*.npz"):
            with np.load(file) as z:
                if "iq" in z:
                    identity.update(z["iq"])
    return identity


def counts_and_strict(z, tag, arm, *, verify_saved=True):
    pred = z[f"{arm}_position"]
    n = z[f"{arm}_count"]
    truth, order = z["truth"], z["truth_count"]
    assert np.issubdtype(n.dtype, np.integer) and ((0 <= n) & (n <= 10)).all()
    assert np.isfinite(pred).all() and np.isfinite(truth).all()
    count = np.stack([detection.match(p[:k], t[:c]) for p, k, t, c in zip(pred, n, truth, order)])
    if verify_saved:
        np.testing.assert_array_equal(count, z[f"{arm}_counts"])
    under = np.maximum(order - n, 0)
    over = np.maximum(n - order, 0)
    wrong_location = np.minimum(n, order) - count[:, 0]
    np.testing.assert_array_equal(count[:, 2], under + wrong_location)
    np.testing.assert_array_equal(count[:, 1], over + wrong_location)
    strict = None
    if tag == "fresh_pair":
        _, tol = data.truth_labels(truth[:, :2])
        use = n == 2
        strict = np.zeros(len(n), dtype=bool)
        strict[use] = score.strict_match(pred[use, :2], truth[use, :2], tol[use])["success"]
        if verify_saved:
            np.testing.assert_array_equal(strict, z[f"{arm}_strict"])
    return count, strict, np.column_stack((under, over, wrong_location))


def check_records(out, summary, seen):
    spec = {x["tag"]: x for x in summary["test_specs"]}
    assert spec.keys() == summary["results"].keys()
    report = {}
    for tag, item in summary["results"].items():
        with np.load(out / f"{tag}.npz") as z:
            assert len(z["iq"]) == spec[tag]["n"]
            include(seen, z["iq"])
            first = z["first"]
            assert np.isfinite(first).all()
            np.testing.assert_array_equal(z["network_count"] > 0, first > summary["calibration"]["cutoff"])
            emitted = np.arange(10) < z["network_count"][:, None]
            assert not z["network_position"][~emitted].any()
            groups = strata(z, tag)
            if tag != "noise":
                groups.update({f"K{int(k)}": z["truth_count"] == k for k in np.unique(z["truth_count"])})
            recomputed = {arm: counts_and_strict(z, tag, arm) for arm in ARMS}
            decomposition = {}
            for label, mask in groups.items():
                decomposition[label] = {}
                for arm, (counts, strict, errors) in recomputed.items():
                    metrics = detection.summarize(counts[mask])
                    if strict is not None:
                        metrics["strict"] = int(strict[mask].sum())
                    assert metrics == item[label][arm], (tag, label, arm)
                    under, over, misplaced = errors[mask].sum(0)
                    decomposition[label][arm] = dict(under_count=int(under), over_count=int(over),
                                                     unmatched_location=int(misplaced))
            if tag != "noise":
                delta = interval(recomputed["network"][0], recomputed["LS"][0])
                np.testing.assert_allclose(delta, item["paired_ci"], rtol=0, atol=1e-14)
            report[tag] = dict(n=len(first), strata=len(groups), errors=decomposition)
    return report


def check_timing(summary, seen):
    raw = {arm: [] for arm in ARMS}
    groups = {}
    for tag, timings in summary["timing"].items():
        include(seen, timings["iq"])
        assert len(timings["iq"]) == 8
        groups[tag] = {}
        for arm, total in raw.items():
            values = np.asarray(timings["times_ms"][arm])
            assert values.shape == (8,) and np.isfinite(values).all() and (values > 0).all()
            total.extend(values)
            groups[tag][arm] = float(np.median(values))
    assert summary["results"].keys() == groups.keys()
    return dict(groups=groups, pooled={arm: dict(
        n=len(v), median=float(np.median(v)), mean=float(np.mean(v)), p95=float(np.percentile(v, 95)))
        for arm, v in raw.items()})


def audit(out=OUT):
    trained = json.loads((out / "training.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert trained["sources"] == summary["sources"]
    for name, expected in summary["sources"].items():
        assert data.digest(Path(__file__).with_name(name)) == expected
    assert data.digest(out / "network.pt") == trained["weight_sha256"] == summary["weight_sha256"]
    baseline = AREA / "pursuit_readout_gpu_v1" / "summary.json"
    assert data.digest(baseline) == summary["baseline_source"]
    assert json.loads(baseline.read_text())["cutoffs"]["LS"] == summary["ls_cutoff"]
    seen = previous()
    train = (out / "train_iq.txt").read_text().splitlines()
    assert len(train) == trained["records"] == sum(x["n"] for x in trained["populations"])
    assert len(trained["loss"]) == trained["epochs"] and np.isfinite(trained["loss"]).all()
    include(seen, train)
    with np.load(out / "calibration.npz") as z:
        include(seen, z["iq"])
        assert detection.cutoff(z["score"]) == summary["calibration"]
    groups = check_records(out, summary, seen)
    timing = check_timing(summary, seen)
    (out / "audit.json").write_text(json.dumps(dict(exact=True, training=len(train),
        results=groups, timing=timing), indent=2))
    print({tag: entry["n"] for tag, entry in groups.items()}, timing["pooled"])


if __name__ == "__main__":
    audit()
