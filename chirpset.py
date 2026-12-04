"""Run the frozen ChirpSet estimator on finite complex baseband samples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rerun.k2_initial_jump_20261202.detect_frozen_chirpset import load_signals


def infer_cpu(signals):
    import torch
    from rerun.k2_initial_jump_20261202 import axis_profile_refinement, frozen_inference_reuse, replay_frozen_paper

    root = Path(__file__).resolve().parent
    model_path = root / "results/axis_consistency_fix_20261203/model.json"
    profile_path = root / "results/paired_spacing_check_20261204/model.json"
    config = replay_frozen_paper.load(profile_path)
    if config["base_model_sha256"] != replay_frozen_paper.digest(model_path):
        raise ValueError("The geometry configuration does not match the frozen weights.")
    for name, expected in config["source_sha256"].items():
        source = Path(axis_profile_refinement.__file__).with_name(name)
        if replay_frozen_paper.digest(source) != expected:
            raise ValueError(f"The published inference source has changed: {name}")

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows = []
    with torch.inference_mode():
        model = replay_frozen_paper.frozen_model(model_path, root, device="cpu")
        profile = axis_profile_refinement.AxisProfileRefinement(model[0][1])
        for signal in signals:
            waveform = torch.from_numpy(signal[None])
            _, position, count, selected, revised = frozen_inference_reuse.predict_batch(model, waveform)
            position, count, changed = profile(waveform, position, count)
            revised = revised.masked_fill(changed, -1)
            rows.append((position.numpy(), count.numpy(), selected.numpy(), revised.numpy(), changed.numpy()))
    fields = ("position", "count", "selected", "revised", "profile_refined")
    return {name: np.concatenate(values) for name, values in zip(fields, zip(*rows))}, hashlib.sha256(
        profile_path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Complex .npy or .npz with a signals array.")
    parser.add_argument("--out", required=True, type=Path, help="Path for the new .npz output.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="PyTorch execution device.")
    args = parser.parse_args()
    if args.out.suffix != ".npz" or args.out.exists():
        parser.error("--out must be an unused .npz path.")
    try:
        signals, input_sha = load_signals(args.input)
        if args.device == "cuda":
            from rerun.k2_initial_jump_20261202.detect_frozen_chirpset import infer
        else:
            infer = infer_cpu
        estimates, model_sha = infer(signals)
        receipt = json.dumps(dict(model_sha256=model_sha, input_sha256=input_sha, device=args.device, batch_size=1))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as output:
            np.savez_compressed(output, **estimates, receipt=receipt)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved {len(signals)} estimates to {args.out}")


if __name__ == "__main__":
    main()
