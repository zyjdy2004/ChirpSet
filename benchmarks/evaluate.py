"""Recompute mixed detection and noise false alarms from archived estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
METHODS = ("FRFT-Net", "RFT", "LVD", "FRFT", "Iterative LS", "ChirpSet")


def score_group(truth, counts, positions, estimated_counts):
    tp = 0
    for actual, k, points, khat in zip(truth, counts, positions, estimated_counts, strict=True):
        distance = np.linalg.norm((actual[:k, None] - points[None, :khat]) / [64.0, 256.0], axis=-1)
        row, column = linear_sum_assignment(distance)
        tp += int(np.count_nonzero(distance[row, column] < 0.05))
    total = int(counts.sum())
    estimated = int(estimated_counts.sum())
    return {
        "tp": tp,
        "fp": estimated - tp,
        "fn": total - tp,
        "f1": 2 * tp / max(total + estimated, 1),
        "nonempty_records": int(np.count_nonzero(estimated_counts)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-predictions", type=Path, help="Optional predictions for the released mixed-test IQ.")
    args = parser.parse_args()
    reference = json.loads((HERE / "reference_metrics.json").read_text(encoding="utf-8"))["synthetic"]
    for file, tag in (("mixed_test.npz", "detection/mixed"), ("noise_test.npz", "detection/test_noise")):
        with np.load(HERE / file) as data:
            truth, counts = data["truth"], data["k"]
            print(f"\n{tag} ({len(counts)} observations)")
            for method in METHODS:
                positions, estimated_counts = data[f"{method}.position"], data[f"{method}.count"]
                result = score_group(truth, counts, positions, estimated_counts)
                assert all(np.isclose(value, reference[tag][method][metric]) for metric, value in result.items())
                if tag == "detection/mixed":
                    print(f"{method:14} F1 {100*result['f1']:6.2f}%  TP {result['tp']:4}  FP {result['fp']:4}")
                else:
                    print(f"{method:14} nonempty {result['nonempty_records']:4} / {len(counts)}")
            if args.mixed_predictions and tag == "detection/mixed":
                with np.load(args.mixed_predictions) as predictions:
                    result = score_group(truth, counts, predictions["position"], predictions["count"])
                print(f"{'Your ChirpSet':14} F1 {100*result['f1']:6.2f}%  TP {result['tp']:4}  FP {result['fp']:4}")


if __name__ == "__main__":
    main()
