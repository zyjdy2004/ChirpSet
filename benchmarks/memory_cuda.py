"""Measure peak PyTorch CUDA allocation for the frozen single-record path."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rerun.k2_initial_jump_20261202.detect_frozen_chirpset import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/memory_cuda.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and a visible GPU are required.")
    with np.load(ROOT / "benchmarks/mixed_test.npz") as data:
        signals = np.ascontiguousarray(data["signals"][:48], dtype=np.complex128)
        expected_counts = data["ChirpSet.count"][:48].copy()
    torch.cuda.reset_peak_memory_stats()
    result, identity = infer(signals)
    torch.cuda.synchronize()
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "model_sha256": identity,
        "records": len(signals),
        "batch_size": 1,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "matching_archived_counts": int(np.count_nonzero(result["count"] == expected_counts)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
