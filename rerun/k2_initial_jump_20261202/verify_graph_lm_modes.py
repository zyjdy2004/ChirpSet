"""Check graph and eager inference on single records outside the timing set."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_graph_lm_step as graph_run


SETS = ("pair/f_2_snr+0.npz", "pair/f_2_snr+10.npz", "pair/g_16_snr+0.npz",
        "detection/count10.npz", "detection/test_noise.npz")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    control = graph_run.control
    replay = control.replay
    root = Path(__file__).resolve().parents[2]
    area = root/"results/axis_consistency_fix_20261203"
    identity = area/"model.json"
    archive = root/"results/ojsp_selected_20261126"
    tasks = {item["relative_path"]: item for item in replay.load(root/"results/paper_state_20261127/manifest.json")["tasks"]}
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    eager, graph = control.ConstantLMSolver(device), graph_run.GraphSolver(device)
    models = [((env[0], solver, *env[2:]), *heads) for solver in (eager, graph)]
    with np.load(archive/"detection/mixed.npz", allow_pickle=False) as source:
        warmup = replay.load(area/"full/timing.json")["warmup"]
        inputs = source["signals"][:warmup]
    for x in torch.as_tensor(inputs, device=device).split(1):
        control.inference.predict_batch(models[1], x)
    graph.capture = False
    details = {}
    for tag in SETS:
        p = archive/tag
        assert replay.digest(p) == tasks[tag]["sha256"]
        stage = graph.graph_steps, graph.eager_steps
        with np.load(p, allow_pickle=False) as data:
            full = data["signals"]
            assert len(full) == tasks[tag]["n"]
            indices = np.linspace(0, len(full)-1, 24, dtype=int)
            waves = full[indices]
        gated = 0
        for i, x in zip(indices, torch.as_tensor(waves, device=device).split(1)):
            ref, observed = (control.inference.predict_batch(model, x) for model in models)
            assert all(torch.equal(a, b) for a, b in zip(ref, observed)), (tag, int(i))
            gated += int(ref[2][0] > 0)
        details[tag] = dict(records=len(indices), indices=indices.tolist(), expected_input_sha256=tasks[tag]["sha256"],
                            exact_coordinates_counts_and_choices=True, admitted=gated,
                            graph_steps=graph.graph_steps-stage[0], fallback_fits=graph.eager_steps-stage[1])
        print("VERIFIED", tag, gated, details[tag]["graph_steps"], flush=True)
    result = dict(total_records=sum(group["records"] for group in details.values()), groups=details,
                  failed_solves=graph.failed, graph_source_sha256=replay.digest(Path(graph_run.__file__)),
                  model_sha256=replay.digest(identity), device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
