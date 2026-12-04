"""Check unconditional bias, variance, and MSE at one off-grid chirp."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rerun.k2_initial_jump_20261202.replay_frozen_paper import frozen_model
from rerun.gidlund_20261124.ls_detection import fit_path

TRUE = np.array([3.27, 13.4])
SNR = (-10, 0, 10)
NUM_RECORDS = 1000
SEED = 2026120406


def summarize(estimate):
    errors = estimate - TRUE
    return {
        "bias": errors.mean(axis=0).tolist(),
        "variance": errors.var(axis=0, ddof=0).tolist(),
        "mse": (errors ** 2).mean(axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/fixed_chirp.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model_path = ROOT / "results/axis_consistency_fix_20261203/model.json"
    (network, solver, *_), *_ = frozen_model(model_path, ROOT, device="cpu")
    rng = np.random.default_rng(SEED)
    t = (np.arange(128) - 64) / 128
    atom = np.exp(1j * np.pi * (2 * TRUE[0] * t + TRUE[1] * t**2))
    design = np.column_stack([2 * np.pi * t, np.pi * t**2])
    design -= design.mean(axis=0)
    information = 2 * design.T @ design
    rows = {}
    with torch.inference_mode():
        for snr in SNR:
            phase = rng.uniform(-np.pi, np.pi, NUM_RECORDS)
            signal = np.exp(1j * phase[:, None]) * atom
            noise = (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)) / np.sqrt(2)
            noisy = signal + 10**(-snr / 20) * noise
            chirp, ls = [], []
            for chunk in np.array_split(noisy, 32):
                x = torch.from_numpy(chunk)
                c64 = x.to(torch.complex64)
                raw, power = network.raw_field(c64)
                start, _ = network.propose(raw, power, c64, x.real.new_empty(len(x), 0, 2),
                                           torch.zeros(len(x), dtype=torch.long))
                fitted, *_ = solver.fit(x, start[:, None].double(), iterations=6)
                chirp.append(fitted[:, 0].cpu().numpy())
                fitted_path, _ = fit_path(solver, x, max_components=1)
                ls.append(np.asarray(fitted_path[:, 0, 0]))
            rows[str(snr)] = {
                "ChirpSet": summarize(np.concatenate(chirp)),
                "Iterative LS": summarize(np.concatenate(ls)),
                "unbiased_crb": (np.diag(np.linalg.inv(information)) * 10**(-snr / 10)).tolist(),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"truth": TRUE.tolist(), "seed": SEED, "records_per_snr": NUM_RECORDS,
                                    "snr_db": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved unconditional bias, variance, and MSE to {args.out}")


if __name__ == "__main__":
    main()
