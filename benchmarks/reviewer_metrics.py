"""Rescore frozen detections at multiple tolerances and compute a set error."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
METHODS = ("FRFT-Net", "RFT", "LVD", "FRFT", "Iterative LS", "ChirpSet")
TOLERANCES = (0.025, 0.05, 0.075)
SET_CUTOFF = 0.05


def audit_group(truth, counts, positions, orders):
    hits = np.zeros(len(TOLERANCES), dtype=np.int64)
    set_errors = np.empty(len(counts))
    for n, (target, count, estimate, order) in enumerate(zip(truth, counts, positions, orders, strict=True)):
        distance = np.linalg.norm((target[:count, None] - estimate[None, :order]) / [64.0, 256.0], axis=-1)
        row, column = linear_sum_assignment(distance)
        hits += (distance[row, column, None] < np.array(TOLERANCES)).sum(axis=0)
        clipped = np.minimum(distance, SET_CUTOFF)
        row, column = linear_sum_assignment(clipped)
        set_errors[n] = clipped[row, column].sum() + 0.5 * SET_CUTOFF * abs(count - order)
    return {
        "f1": {str(t): float(2 * h / max(counts.sum() + orders.sum(), 1)) for t, h in zip(TOLERANCES, hits)},
        "mean_set_error": float(set_errors.mean()),
    }


def count_both(truth, positions, orders, tolerance):
    recovered, exact = 0, 0
    for target, estimate, order in zip(truth, positions, orders, strict=True):
        if order < 2:
            continue
        eligible = (np.abs(estimate[:order, None] - target[None, :2]) < tolerance).all(-1)
        left, right = np.flatnonzero(eligible[:, 0]), np.flatnonzero(eligible[:, 1])
        success = bool(np.any(left[:, None] != right[None, :]))
        recovered += success
        exact += int(success and order == 2)
    return {"pair_recovery": recovered, "exact_two_recovery": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/reviewer_metrics.json"))
    args = parser.parse_args()
    with np.load(HERE / "mixed_test.npz") as mixed:
        mixed_rows = {m: audit_group(mixed["truth"], mixed["k"], mixed[f"{m}.position"], mixed[f"{m}.count"])
                      for m in METHODS}
    snr_rows = {}
    with np.load(HERE / "reviewer_grouped_estimates.npz") as sweeps:
        for group in ("2-5", "6-9"):
            snr_rows[group] = {}
            for snr in range(-15, 31, 5):
                mask = (sweeps["group"] == group) & (sweeps["snr"] == snr)
                assert mask.sum() == 320
                snr_rows[group][str(snr)] = {
                    method: audit_group(sweeps["truth"][mask], sweeps["k"][mask],
                                        sweeps[f"{method}.position"][mask], sweeps[f"{method}.count"][mask])
                    for method in METHODS
                }
    pair_rows = {}
    with np.load(HERE / "reviewer_pair_estimates.npz") as pairs:
        for factor in (0.5, 1.0, 1.5):
            totals = {m: {"pair_recovery": 0, "exact_two_recovery": 0} for m in ("ChirpSet", "Iterative LS")}
            for axis, gap, snr in sorted(set(zip(pairs["axis"], pairs["gap"], pairs["snr"]))):
                mask = (pairs["axis"] == axis) & (pairs["gap"] == gap) & (pairs["snr"] == snr)
                tolerance = factor * np.array([0.5, 2.0])
                tolerance[axis] = min(tolerance[axis], gap / 3)
                for method, result in totals.items():
                    cell = count_both(pairs["truth"][mask], pairs[f"{method}.position"][mask],
                                      pairs[f"{method}.count"][mask], tolerance)
                    for name, value in cell.items():
                        result[name] += value
            pair_rows[str(factor)] = totals
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"mixed": mixed_rows, "snr_groups": snr_rows,
                                    "pair_tolerance_scales": pair_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved mixed, grouped SNR, and pair-sensitivity results to {args.out}")


if __name__ == "__main__":
    main()
