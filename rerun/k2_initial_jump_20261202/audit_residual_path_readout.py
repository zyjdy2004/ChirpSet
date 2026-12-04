"""Independently score the complete-path experiment from stored output coordinates."""
import json
from pathlib import Path

import numpy as np

from rerun.k2_initial_jump_20261202 import audit_residual_aperture_network as direct


OUT = direct.AREA / "residual_path_readout_gpu_v1"
PREVIOUS = direct.AREA / "residual_candidate_readout_gpu_v1"
ARMS = ("LS", "direct", "greedy", "path")
ORDERS = np.r_[np.arange(1, 11), np.full(8, 2), np.full(4, 3)]


def prior_hashes():
    seen = direct.previous()
    for directory in (direct.OUT, PREVIOUS):
        direct.include(seen, (directory / "train_iq.txt").read_text().splitlines())
        for file in directory.glob("*.npz"):
            with np.load(file) as z:
                if "iq" in z:
                    direct.include(seen, z["iq"])
        previous = json.loads((directory / "summary.json").read_text())
        for entry in previous["timing"].values():
            direct.include(seen, entry["iq"])
    return seen


def check_training(summary, seen):
    training = json.loads((OUT / "training.json").read_text())
    assert summary["training"] == training
    names = (
        ("head_sha256", OUT / "head.pt"),
        ("parent_sha256", direct.OUT / "network.pt"),
        ("greedy_sha256", PREVIOUS / "head.pt"),
        ("source_sha256", Path(__file__).with_name("residual_path_readout.py")),
    )
    for key, p in names:
        assert training[key] == direct.data.digest(p)
    cutoff = json.loads((direct.OUT / "calibration.json").read_text())["cutoff"]
    assert cutoff == summary["cutoff"]
    baseline = direct.AREA / "pursuit_readout_gpu_v1" / "summary.json"
    assert json.loads(baseline.read_text())["cutoffs"]["LS"] == summary["ls_cutoff"]
    with np.load(OUT / "training_features.npz") as z:
        np.testing.assert_array_equal(ORDERS, z["orders"])
        np.testing.assert_array_equal(ORDERS, training["orders"])
        n = training["eligible"]
        assert z["features"].shape == (n, len(ORDERS), 50)
        assert np.isfinite(z["features"]).all()
        assert z["tp"].shape == z["strict"].shape == (n, len(ORDERS))
        assert ((0 <= z["tp"]) & (z["tp"] <= ORDERS)).all()
        assert np.isin(z["strict"], (0, 1)).all() and not z["strict"][:, ORDERS != 2].any()
    assert len(training["loss"]) == 40 and np.isfinite(training["loss"]).all()
    hashes = (OUT / "train_iq.txt").read_text().splitlines()
    assert len(hashes) == training["records"] == sum(x["n"] for x in training["populations"])
    direct.include(seen, hashes)


def score_all(summary, seen):
    specs = {s["tag"]: s for s in summary["test_specs"]}
    assert specs.keys() == summary["results"].keys()
    reports = {}
    for tag, expected in summary["results"].items():
        with np.load(OUT / f"{tag}.npz") as z:
            assert len(z["iq"]) == specs[tag]["n"]
            direct.include(seen, z["iq"])
            k, idx = z["path_count"], z["candidate_id"]
            active = z["direct_count"] > 0
            np.testing.assert_array_equal(k > 0, active)
            np.testing.assert_array_equal(z["greedy_count"] > 0, active)
            assert (idx[~active] == -1).all() and ((0 <= idx[active]) & (idx[active] < len(ORDERS))).all()
            np.testing.assert_array_equal(k[active], ORDERS[idx[active]])
            assert not z["path_position"][~(np.arange(10) < k[:, None])].any()

            strata = direct.strata(z, tag)
            if tag != "noise":
                strata.update({f"K{int(n)}": z["truth_count"] == n for n in np.unique(z["truth_count"])})
            values = {arm: direct.counts_and_strict(z, tag, arm) for arm in ARMS}
            for label, mask in strata.items():
                for arm, (event, strict, _) in values.items():
                    stats = direct.detection.summarize(event[mask])
                    if strict is not None:
                        stats["strict"] = int(strict[mask].sum())
                    assert stats == expected[label][arm], (tag, label, arm)
            if tag != "noise":
                for arm in ARMS[:-1]:
                    ci = direct.interval(values["path"][0], values[arm][0])
                    np.testing.assert_allclose(ci, expected["paired_ci"][arm], rtol=0, atol=1e-14)
            reports[tag] = dict(n=len(k), strata=len(strata), candidate_hist=np.bincount(
                idx[active], minlength=len(ORDERS)).tolist())
    return reports


def audit():
    summary = json.loads((OUT / "summary.json").read_text())
    seen = prior_hashes()
    check_training(summary, seen)
    reports = score_all(summary, seen)
    timing = {arm: [] for arm in ARMS}
    assert reports.keys() == summary["timing"].keys()
    for entry in summary["timing"].values():
        direct.include(seen, entry["iq"])
        assert len(entry["iq"]) == 8
        for arm, samples in timing.items():
            ms = np.asarray(entry["times_ms"][arm])
            assert ms.shape == (8,) and np.isfinite(ms).all() and (ms > 0).all()
            samples.extend(ms)
    pooled = {arm: dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v)),
                        p95=float(np.percentile(v, 95))) for arm, v in timing.items()}
    (OUT / "audit.json").write_text(json.dumps(dict(exact=True, groups=reports, timing_pooled=pooled), indent=2))
    print({tag: report["n"] for tag, report in reports.items()}, pooled)


if __name__ == "__main__":
    audit()
