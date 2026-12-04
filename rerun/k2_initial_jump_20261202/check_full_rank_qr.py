"""Qualify a full-rank fast path for the frozen transition detector."""

import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from rerun.k2_initial_jump_20261202.cached_detection_ls import CachedDetectionLS
from rerun.k2_initial_jump_20261202 import set_transition_readout as run


class FullRankQR(CachedDetectionLS):
    """Avoid indexed copies when every candidate uses the original QR solve."""

    def _linear_state(self, x, p):
        atoms = self.atoms(p)
        q, r = torch.linalg.qr(atoms, mode="reduced")
        diagonal = r.diagonal(dim1=-2, dim2=-1).abs()
        safe = diagonal.amin(1) > 1e-5 * diagonal.amax(1)
        if bool(safe.all()):
            inverse = torch.linalg.solve_triangular(r, q.mH, upper=True)
        else:
            inverse = torch.empty((len(x), p.shape[1], x.shape[1]), device=x.device, dtype=x.dtype)
            if bool(safe.any()):
                inverse[safe] = torch.linalg.solve_triangular(r[safe], q[safe].mH, upper=True)
            inverse[~safe] = torch.linalg.pinv(atoms[~safe], rtol=1e-10)
        amplitude = (inverse @ x[..., None])[..., 0]
        residual = x - (atoms @ amplitude[..., None])[..., 0]
        return atoms, inverse, amplitude, residual


def replay(env, old, head, norm, parent, folder):
    report = {}
    for i, spec in enumerate(parent["specs"]):
        tag = spec["tag"]
        a = run.pursuit.population(spec, parent["seeds"]["test"] + i)
        parts = {arm: [] for arm in run.ARMS[3:]}
        signals = torch.as_tensor(a["signals"], device=env[1].device)
        for x in signals.split(run.base.base.BATCH):
            for arm, pair in run.predict(env, old, head, norm, x, run.ARMS[3:]).items():
                parts[arm].append(tuple(value.cpu().numpy() for value in pair))
        block = {}
        with np.load(folder / f"{tag}.npz") as z:
            np.testing.assert_array_equal(run.joint.iq_hashes(a["signals"]), z["iq"])
            for arm, batches in parts.items():
                pos, count = (np.concatenate(values) for values in zip(*batches))
                event, strict = run.pursuit.summarize(a, pos, count, tag)
                delta = abs(pos - z[f"{arm}_position"]).max((1, 2))
                changed = count != z[f"{arm}_count"]
                changed_event = (event != z[f"{arm}_counts"]).any(1)
                changed_strict = strict != z[f"{arm}_strict"] if strict is not None else np.zeros_like(changed)
                differs = changed | changed_event | changed_strict | (delta > 1e-6)
                block[arm] = dict(records=len(count), max_delta=float(delta.max()),
                                  count_changes=int(changed.sum()), ordinary_changes=int(changed_event.sum()),
                                  strict_changes=int(changed_strict.sum()),
                                  outside_tolerance=int((delta > 1e-6).sum()),
                                  distinct_iq=z["iq"][differs].tolist())
        report[tag] = block
        print("replay", tag, block, flush=True)
    return report


def measure(envs, old, head, norm, parent):
    report = {}
    for i, spec in enumerate(parent["specs"]):
        tag = spec["tag"]
        a = run.pursuit.population(dict(spec, n=12), parent["seeds"]["timing"] + i)
        iq = run.joint.iq_hashes(a["signals"][4:])
        np.testing.assert_array_equal(iq, parent["timing"][tag]["iq"])
        samples = [[], []]
        output_changes = 0
        max_delta = 0.
        for j, observation in enumerate(a["signals"]):
            outputs = [None, None]
            for k in (j % 2, 1 - j % 2):
                env = envs[k]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                signal = torch.as_tensor(observation[None], device=env[1].device)
                pos, order = run.predict(env, old, head, norm, signal, ("transition",))["transition"]
                outputs[k] = pos.cpu().numpy(), order.cpu().numpy()
                torch.cuda.synchronize()
                if j >= 4:
                    samples[k].append((time.perf_counter_ns() - start) * 1e-6)
            if j >= 4:
                delta = float(abs(outputs[0][0] - outputs[1][0]).max())
                output_changes += int(delta > 1e-6 or bool((outputs[0][1] != outputs[1][1]).any()))
                max_delta = max(max_delta, delta)
        report[tag] = dict(iq=iq, original_ms=samples[0], full_rank_ms=samples[1],
                           output_changes=output_changes, max_delta=max_delta)
        print("timing", tag, [float(np.median(v)) for v in samples], output_changes, flush=True)
    return report


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = run.joint.base.AREA
    folder = root / run.RUN_NAME
    parent = json.loads((folder / "summary.json").read_text())
    out = folder / "full_rank_qr_check.json"
    if out.exists():
        raise FileExistsError(out)
    env, old, _, sources = run.setup(root)
    weight = folder / "head.pt"
    assert parent["training"]["sources"] == sources
    assert parent["training"]["head_sha256"] == run.joint.data.digest(weight)
    assert type(env[1]) is CachedDetectionLS
    fast = [env[0], FullRankQR(device=env[1].device), *env[2:]]
    norm = torch.load(weight, map_location="cuda", weights_only=True)
    head = run.Head(parent["training"]["width"]).cuda().eval()
    head.load_state_dict(norm["state"])
    timing = measure((env, fast), old, head, norm, parent)
    quality = replay(fast, old, head, norm, parent, folder)
    run.detection.dump(out, dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"], quality=quality, timing=timing,
                                parent_sha256=run.joint.data.digest(folder / "summary.json"),
                                source_sha256=run.joint.data.digest(Path(__file__))))


if __name__ == "__main__":
    main()
