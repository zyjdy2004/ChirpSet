"""Verify the explicit reused frozen entry against the published implementation."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as optimized
from rerun.k2_initial_jump_20261202 import replay_frozen_paper as replay
from rerun.k2_initial_jump_20261202.axis_consistency_readout import predict_batch as baseline


def finish(state, model, wave):
    run = replay.frozen.run
    ready = SimpleNamespace(context=lambda *_: state, study=run.study, criteria=run.criteria)
    return baseline(ready, model, wave)


def verify(model, reference, manifest, groups, permissive):
    tasks = {task["relative_path"]: task for task in manifest["tasks"]}
    results = {}
    run = replay.frozen.run
    env, old, _, _ = model
    for group in groups:
        task = tasks[group]
        source = reference / group
        assert replay.digest(source) == task["sha256"]
        with np.load(source, allow_pickle=False) as data:
            waves = data["signals"]
        assert len(waves) == task["n"]
        n_active = 0
        for lo in range(0, len(waves), 32):
            x = torch.as_tensor(waves[lo:lo + 32], dtype=torch.complex128, device=env[1].device)
            original = run.context(env, *old, x)
            cached = optimized.context(env, *old, x)
            for old_value, new_value in zip(original, cached):
                if old_value is None:
                    assert new_value is None
                else:
                    assert torch.equal(old_value, new_value), (group, lo, old_value.shape)
            for old_value, new_value in zip(finish(original, model, x), finish(cached, model, x)):
                assert torch.equal(old_value, new_value), (group, lo, "readout")
            n_active += len(cached[2])
        if permissive:
            assert n_active == len(waves)
        results[group] = dict(records=len(waves), active_records=n_active, input_sha256=task["sha256"],
                              full_candidate_coordinates_orders_features_and_scores_identical=True,
                              outputs_identical=True, permissive=permissive)
        print("VERIFIED", group, results[group], flush=True)
    return results


def timing(model, waves, published):
    assert replay.digest(waves) == published["input_sha256"]
    with np.load(waves, allow_pickle=False) as dataset:
        signal = dataset["signals"][:published["warmup"] + published["n"]]
    n = published["n"]
    run = replay.frozen.run
    times = {"frozen": [], "reused": []}
    for i, wave in enumerate(signal):
        order = bool(i % 2)
        samples = {"frozen": [], "reused": []}
        first = None
        for optimize in (order, not order, not order, order):
            torch.cuda.synchronize()
            started = perf_counter_ns()
            x = torch.as_tensor(wave[None], dtype=torch.complex128, device="cuda")
            estimate = optimized.predict_batch(model, x) if optimize else baseline(run, model, x)
            cpu = tuple(value.cpu().numpy() for value in estimate)
            torch.cuda.synchronize()
            samples["reused" if optimize else "frozen"].append((perf_counter_ns() - started) / 1e6)
            if first is None:
                first = cpu
            for a, b in zip(cpu, first):
                np.testing.assert_array_equal(a, b)
        if i >= published["warmup"]:
            for method in times:
                times[method].append(samples[method])
        if (i + 1) % 12 == 0:
            print("TIMED", i + 1, flush=True)
    delta = np.mean(times["frozen"], axis=1) - np.mean(times["reused"], axis=1)
    draws = np.random.default_rng(20261203).integers(0, n, (5000, n))
    return dict(records=n, warmup=published["warmup"], repeats_per_method=2, milliseconds=times,
                identical_outputs=True, input_sha256=published["input_sha256"],
                paired_median_saved_ms=float(np.median(delta)), faster_records=int((delta > 0).sum()),
                paired_median_saved_ci95=np.quantile(np.median(delta[draws], 1), [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--permissive", action="store_true")
    args = parser.parse_args()
    if args.permissive and not args.groups:
        parser.error("--permissive requires --groups")
    root = Path(__file__).resolve().parents[2]
    current = root / "results/axis_consistency_fix_20261203"
    identity = current / "model.json"
    published = replay.load(current / "full/timing.json")
    assert published["model_sha256"] == replay.digest(identity)
    reference = root / "results/ojsp_selected_20261126"
    manifest = replay.load(root / "results/paper_state_20261127/manifest.json")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = replay.frozen_model(identity, root)
    if args.permissive:
        env, *heads = model
        model = ((*env[:-1], dict(env[-1], cutoff=-float("inf"))), *heads)
    with torch.inference_mode():
        if args.groups:
            results = verify(model, reference, manifest, args.groups, args.permissive)
        else:
            results = timing(model, reference / "detection/mixed.npz", published)
    receipt = dict(results=results, model_sha256=replay.digest(identity), source_sha256=replay.digest(Path(__file__)),
                   optimized_sha256=replay.digest(Path(optimized.__file__)), gpu=torch.cuda.get_device_name(),
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("QUALIFICATION_COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
