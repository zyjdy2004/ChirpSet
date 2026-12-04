"""Capture the fixed twelve shared-coordinate updates without altering their output."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_deferred_tied_rank as deferred
from rerun.k2_initial_jump_20261202 import check_graph_shared_wave as broadcast
from rerun.k2_initial_jump_20261202 import frozen_combined_evidence_reuse as combined
from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as frozen
from rerun.k2_initial_jump_20261202 import verify_graph_lm_modes as quality


replay = deferred.sparse.replay
probe = frozen.reference.probe
ARMS = ("ChirpSet broadcast", "ChirpSet tied graph", "ChirpSet combined graphs", "Iterative LS broadcast")


class TiedGraph(deferred.DeferredTiedFits):
    def __init__(self, device):
        super().__init__(device)
        self.graphs = {}
        self.captured_ms = {}
        self.launches = 0
        self.uncaptured = 0
        self.capture = True

    def run_device(self, solver, x, initial, axis):
        """Same sparse arithmetic as the checked fixed-step path, with a device flag."""
        points = initial.clone()
        points[:, :, axis] = points[:, :, axis].mean(1, keepdim=True)
        other = 1-axis
        free = points[:, :, other]
        near = (free[:, 0]-free[:, 1]).abs() < 1e-3
        points[:, :, other] = torch.where(near[:, None], free.mean(1, keepdim=True)+self.offset[other], free)
        points = points.clamp(self.negative_limit, self.limit)
        state, failed = self.full_rank_state(solver, x, points)
        objective = state[3].abs().square().sum(1)
        initial_objective = objective
        damping = points.new_full((len(points),), .001)
        for _ in range(deferred.sparse.tied.STEPS):
            full = solver._state_jacobian(state)
            jacobian = torch.stack((full[..., axis]+full[..., axis+2], full[..., other], full[..., other+2]), dim=-1)
            hessian = (jacobian.mH@jacobian).real
            gradient = (jacobian.conj()*state[3][..., None]).sum(1).real
            diagonal = hessian.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
            system = hessian+damping[:, None, None]*torch.diag_embed(diagonal)+self.regularizer
            step, info = torch.linalg.solve_ex(system, -gradient, check_errors=False)
            good = info == 0
            shared, first, second = torch.where(good[:, None], step, 0.).unbind(-1)
            step = torch.stack((shared, first, shared, second) if axis == 0 else (first, shared, second, shared),
                               dim=-1).reshape_as(points)
            scale = (step.abs()/self.cap).flatten(1).amax(1).clamp_min(1.)
            candidate = (points+step/scale[:, None, None]).clamp(self.negative_limit, self.limit)
            proposal, bad_rank = self.full_rank_state(solver, x, candidate)
            failed = failed | bad_rank | ~good
            rss = proposal[3].abs().square().sum(1)
            keep = rss < objective
            points = torch.where(keep[:, None, None], candidate, points)
            objective = torch.where(keep, rss, objective)
            state = broadcast.full.partial.control.keep_state(state, proposal, keep)
            damping = torch.where(keep, damping/3, damping*10).clamp(1e-9, 1e9)
        failed = failed | (objective>initial_objective) | ~torch.isfinite(objective)
        failed = failed | (points[:, 0, axis]!=points[:, 1, axis])
        return points, objective, failed.any()

    @torch.inference_mode()
    def __call__(self, solver, x, initial, axis):
        self.calls += 1
        supported = (x.shape == (1, 128) and initial.shape == (1, 2, 2) and x.is_contiguous()
                     and initial.is_contiguous() and not x.is_conj() and not initial.is_neg()
                     and x.dtype == torch.complex128 and initial.dtype == torch.float64
                     and torch.cuda.current_stream() == solver.stream)
        key = (solver, axis)
        graph = self.graphs.get(key)
        if not supported or (graph is None and not self.capture):
            self.uncaptured += 1
            return deferred.paper_tied_fit(solver, x, initial, axis)
        if graph is None:
            start = perf_counter_ns()

            def operation(waves, points):
                return self.run_device(solver, waves, points, axis)

            graph = broadcast.full.IterationGraph(operation, (x, initial), solver.setup)
            torch.cuda.synchronize()
            self.graphs[key] = graph
            self.captured_ms[axis] = (perf_counter_ns()-start)*1e-6
        graph.load((x, initial))
        graph.graph.replay()
        self.launches += 1
        points, objective, failed = graph.status
        if bool(failed):
            self.replays += 1
            return deferred.paper_tied_fit(solver, x, initial, axis)
        return points.clone(), objective.clone()


def exact(a, b, label):
    for expected, observed in zip(a, b):
        np.testing.assert_array_equal(expected, observed, err_msg=label)


def make_receipt(samples):
    ms = np.asarray(samples, dtype=float).mean(axis=-1)
    draw = np.random.default_rng(20261204).integers(len(ms), size=(5000, len(ms)))
    ratio = np.median(ms[draw, 3], axis=1)/np.median(ms[draw, 2], axis=1)
    return dict(records=len(ms), median_ms=dict(zip(ARMS, np.median(ms, axis=0).tolist())),
                p95_ms=dict(zip(ARMS, np.quantile(ms, .95, axis=0).tolist())),
                tied_vs_reference=deferred.sparse.summarize(samples[:, :2]),
                combined_vs_tied=deferred.sparse.summarize(samples[:, 1:3]),
                combined_vs_reference=deferred.sparse.summarize(samples[:, [0, 2]]),
                ls_to_combined_median_ratio=float(np.median(ms[:, 3])/np.median(ms[:, 2])),
                ls_to_combined_ratio_ci95=np.quantile(ratio, [.025,.975]).tolist(),
                combined_faster_than_ls=int((ms[:, 2]<ms[:, 3]).sum()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "matched", "groups"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = Path(__file__).resolve().parents[2]
    archive = root/"results/axis_consistency_fix_20261203"
    identity = archive/"model.json"
    source = root/"results/ojsp_selected_20261126"
    previous = replay.load(archive/"full/timing.json")
    assert replay.digest(identity) == previous["model_sha256"]
    assert replay.digest(source/"detection/mixed.npz") == previous["input_sha256"]
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    solver = broadcast.SharedWaveSolver(device)
    model = ((env[0], solver, *env[2:]), *heads)
    tied = TiedGraph(device)
    cutoff = env[-1]["ls_cutoff"]
    assert cutoff == previous["cutoffs"]["Iterative LS"]
    ls_solver = broadcast.SharedWaveSolver(device) if args.mode == "matched" else None
    ls = replay.frozen.run.base.arbitration.ls_output

    def predict(arm, signal):
        if arm == 3:
            return ls(ls_solver, signal, cutoff)
        tied_fit = deferred.paper_tied_fit if arm == 0 else tied
        with patch.object(probe, "tied_fit", tied_fit):
            entry = combined.predict_batch if arm == 2 else frozen.predict_batch
            return tuple(t.cpu().numpy() for t in entry(model, signal))

    if args.mode == "smoke":
        torch.manual_seed(20261204)
        wave = torch.randn(1,128,device=device,dtype=torch.complex128)
        points = torch.rand(9,1,2,2,device=device,dtype=torch.float64)*40-20
        points[-1] = -128.
        for axis in (0, 1):
            for start in points:
                original = deferred.paper_tied_fit(solver, wave, start, axis)
                result = tied(solver, wave, start, axis)
                exact((t.cpu().numpy() for t in original), (t.cpu().numpy() for t in result), str(axis))
        assert tied.replays >= 2 and len(tied.graphs) == 2
        report = dict(exact_tied_trials=2*len(points))
    else:
        warmup, n = previous["warmup"], previous["n"]
        with np.load(source/"detection/mixed.npz", allow_pickle=False) as data:
            inputs = data["signals"][:warmup+n+64]
        for x in torch.as_tensor(inputs[:warmup], device=device).split(1):
            predict(2, x)
            if ls_solver is not None:
                predict(3, x)
        solver.capture = tied.capture = False
        assert len(tied.graphs) == 2
        if args.mode == "groups":
            tasks = {item["relative_path"]:item for item in
                     replay.load(root/"results/paper_state_20261127/manifest.json")["tasks"]}
            details = {}
            for tag in quality.SETS:
                digest = replay.digest(source/tag)
                assert digest == tasks[tag]["sha256"]
                with np.load(source/tag, allow_pickle=False) as data:
                    ids = np.linspace(0, len(data["signals"])-1, 24, dtype=int)
                    waves = data["signals"][ids]
                launches = tied.launches
                for i, x in zip(ids, torch.as_tensor(waves, device=device).split(1)):
                    exact(predict(0, x), predict(2, x), f"{tag} record {i}")
                details[tag] = dict(records=len(ids), exact=True, input_sha256=digest, indices=ids.tolist(),
                                    tied_launches=tied.launches-launches)
                print("VERIFIED", tag, details[tag]["tied_launches"], flush=True)
            report = dict(groups=details, exact_records=sum(g["records"] for g in details.values()))
        else:
            ls_solver.capture = False
            samples, tied_records = [], []
            for i, wave in enumerate(inputs):
                latency, outputs = [[] for _ in ARMS], {}
                cycle = [(i+j)%len(ARMS) for j in range(len(ARMS))]
                had_tied = tied.launches
                for arm in (*cycle, *reversed(cycle)):
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    result = predict(arm, torch.as_tensor(wave[None],device=device))
                    torch.cuda.synchronize()
                    latency[arm].append((perf_counter_ns()-start)*1e-6)
                    exact(outputs.setdefault(arm, result), result, f"repeat {i} {arm}")
                for arm in (1, 2):
                    exact(outputs[0], outputs[arm], f"record {i} {arm}")
                if i >= warmup:
                    samples.append(latency)
                    tied_records.append(tied.launches>had_tied)
                if (i+1)%12 == 0:
                    print("TIMED", i+1, flush=True)
            raw = np.asarray(samples)
            report = dict(milliseconds=raw.tolist(), tied_records=tied_records,
                          paper=make_receipt(raw[:n]), expanded=make_receipt(raw),
                          tied_only=make_receipt(raw[tied_records]), exact_records=len(inputs), warmup=warmup)

    report.update(tied_calls=tied.calls, tied_graph_launches=tied.launches, rank_or_solve_replays=tied.replays,
                  uncaptured_tied_calls=tied.uncaptured, tied_capture_ms=tied.captured_ms,
                  model_sha256=replay.digest(identity), input_sha256=previous["input_sha256"],
                  device_uuid=os.environ["CUDA_VISIBLE_DEVICES"], torch_version=torch.__version__,
                  source_sha256=replay.digest(Path(__file__)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
