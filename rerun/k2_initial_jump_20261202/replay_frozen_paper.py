"""Replay the frozen ChirpSet on the immutable six-method paper benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_layout_rank_qr as frozen


PRIMARY = ("mixed", "test_noise", "froc", "example", "real_predictions")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locate(root, entry):
    path = root / entry["path"]
    if not path.is_file() and entry["path"].startswith("TSP_review/"):
        path = root / entry["path"].replace("TSP_review/", "results/", 1)
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Frozen artifact identity mismatch: {path}")
    return path


def frozen_model(identity, root, device="cuda"):
    run = frozen.run
    settings = load(identity)
    assert (settings["decision"], settings["solver"]) == ("transition", "LayoutRankQR")
    checkpoints = {key: locate(root, record) for key, record in settings["weights"].items()}
    for record in settings["sources"].values():
        locate(root, record)
    assert settings["strict_weight"] == run.STRICT_WEIGHT and settings["size_penalty"] == run.detection.RATIO
    path = run.reference.path
    state = {
        key: torch.load(checkpoint, map_location=device, weights_only=True)
        for key, checkpoint in checkpoints.items()
    }
    proposer = path.base.ResidualApertureNetwork().to(device).eval()
    proposer.load_state_dict(state["residual_proposer"])

    def reader(factory, key):
        checkpoint = state[key]
        network = factory(len(checkpoint["mean"])).to(device).eval()
        network.load_state_dict(checkpoint["state"])
        return network, checkpoint

    path_reader = reader(path.Readout, "path_reader")
    shrink = reader(run.base.model_from_width, "subset_reference")
    predictive = reader(run.reference.Readout, "predictive_reader")
    head, norm = reader(run.Head, "transition_reader")
    prior = dict(cutoff=settings["presence_logit_cutoff"], ls_cutoff=settings["ls_cutoff"])
    if settings.get("axis_consistency", False):
        locate(root, settings["sources"]["axis_consistency_readout.py"])
        prior["axis_consistency"] = True
    env = (proposer, frozen.LayoutRankQR(device=device), *path_reader, prior)
    return env, (*shrink, *predictive), head, norm


@torch.inference_mode()
def predict(model, signals, kind, froc, batch, previous=None):
    env, old, head, norm = model
    net, solver = env[:2]
    parts = {}

    def save(**arrays):
        for key, value in arrays.items():
            parts.setdefault(key, []).append(value.cpu().numpy())

    def detect(environment, waveforms):
        if environment[-1].get("axis_consistency", False):
            from rerun.k2_initial_jump_20261202.axis_consistency_readout import predict_batch

            _, corrected, counts, _, _ = predict_batch(frozen.run, (environment, old, head, norm), waveforms)
            return corrected, counts
        return frozen.run.predict(environment, old, head, norm, waveforms, ("transition",))["transition"]

    for begin in range(0, len(signals), batch):
        window = slice(begin, begin + batch)
        if previous is not None:
            regular_pair = np.any(previous["count"][window] == 2)
            permissive_pair = froc and np.any(previous["froc_count"][window] == 2)
            if kind == "single" or not (regular_pair or permissive_pair):
                for key, values in previous.items():
                    parts.setdefault(key, []).append(values[window])
                continue
        x = torch.as_tensor(signals[window], dtype=torch.complex128, device="cuda")
        if kind == "single" or froc:
            raw, power = net.raw_field(x.to(torch.complex64))
            seed, reliability = net.propose(raw, power, x.to(torch.complex64), x.real.new_empty(len(x), 0, 2),
                                            torch.zeros(len(x), device=x.device, dtype=torch.long))
            if kind == "single":
                positions, *_ = solver.fit(x, seed[:, None].double(), iterations=6)
                save(position=positions, count=torch.ones_like(reliability, dtype=torch.long))
                continue
            permissive = (*env[:4], dict(env[4], cutoff=-float("inf")))
            p_all, k_all = detect(permissive, x)
            save(froc_position=p_all, froc_count=k_all, presence=reliability)
        positions, counts = detect(env, x)
        save(position=positions, count=counts)
    return {key: np.concatenate(values) for key, values in parts.items()}


def replay(task, args, model):
    relative = Path(task["relative_path"])
    source = args.reference / relative
    target = args.out / relative
    meta = target.with_suffix(".json")
    archive = args.baseline / relative
    baseline = load(archive.with_suffix(".json"))
    if digest(source) != task["sha256"] or baseline["input_sha256"] != task["sha256"]:
        raise ValueError(f"Input mismatch across methods: {relative}")
    if digest(archive) != baseline["sha256"]:
        raise ValueError(f"Archived comparator mismatch: {relative}")
    if target.exists() and meta.exists():
        old = load(meta)
        assert old["input_sha256"] == task["sha256"] and old["output_sha256"] == digest(target)
        assert old["model_sha256"] == digest(args.identity)
        return
    start = time.perf_counter()
    with np.load(source, allow_pickle=False) as data:
        x = data["signals"]
    assert x.shape == (task["n"], 128)
    previous = None
    if args.reuse_frozen:
        prior_path = args.reuse_frozen / relative
        prior_binding = load(prior_path.with_suffix(".json"))
        assert prior_binding["input_sha256"] == task["sha256"]
        assert prior_binding["batch"] == args.batch
        assert prior_binding["model_sha256"] == load(args.identity)["parent_model_sha256"]
        assert digest(prior_path) == prior_binding["output_sha256"]
        with np.load(prior_path, allow_pickle=False) as data:
            previous = dict(data)
    result = predict(model, x, task["kind"], task["tag"] == "froc", args.batch, previous)
    if previous is not None:
        np.testing.assert_array_equal(result["count"], previous["count"])
        not_pair = result["count"] != 2
        np.testing.assert_array_equal(result["position"][not_pair], previous["position"][not_pair])
        if task["tag"] == "froc":
            np.testing.assert_array_equal(result["presence"], previous["presence"])
            np.testing.assert_array_equal(result["froc_count"], previous["froc_count"])
            not_pair = result["froc_count"] != 2
            np.testing.assert_array_equal(result["froc_position"][not_pair], previous["froc_position"][not_pair])
    assert len(result["position"]) == task["n"] and np.isfinite(result["position"]).all()
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **result)
    pending.replace(target)
    info = dict(input_sha256=task["sha256"], baseline_sha256=baseline["sha256"],
                source_sha256=digest(Path(__file__)), model_sha256=digest(args.identity),
                output_sha256=digest(target), batch=args.batch, n=task["n"],
                seconds=time.perf_counter() - start)
    if previous is not None:
        info["parent_output_sha256"] = prior_binding["output_sha256"]
    meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(relative.as_posix(), task["n"], f"{info['seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("identity", "manifest", "reference", "baseline", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--shard", required=True, type=int, choices=range(4))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--reuse-frozen", type=Path,
                        help="Reuse batches that cannot change under the order-preserving axis check.")
    args = parser.parse_args()
    if args.reuse_frozen and not load(args.identity).get("axis_consistency"):
        parser.error("--reuse-frozen requires an axis-consistency model identity")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = Path(__file__).resolve().parents[2]
    model = frozen_model(args.identity, root)
    tasks = [task for task in load(args.manifest)["tasks"] if task["shard"] == args.shard]
    tasks.sort(key=lambda task: (task["tag"] not in PRIMARY, task["kind"] == "amplitude_grid"))
    for task in tasks:
        if args.only is None or task["tag"] in args.only:
            replay(task, args, model)
    print("REPLAY_COMPLETE", args.shard, flush=True)


if __name__ == "__main__":
    main()
