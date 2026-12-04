"""CPU-only, saved-output evaluation of the finite known-K2 initial-jump screen.

No training, model import, torch import, GPU access, or nonlinear fitting occurs.
Run only after the parent declares all products complete::

    python -B rerun/k2_initial_jump_20261202/score.py --root PROJECT_ROOT
    python -B rerun/k2_initial_jump_20261202/score.py --study TSP_review/k2_initial_jump_20261202

The new exclusive destination is STUDY/score/{summary.json,records.npz,RESULT.md}.
This is new development validation, never independent confirmation. All estimates
are two outputs; H0 and unknown-K performance are outside this experiment.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import pickle
import platform
import sys
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
NAME = "k2_initial_jump_20261202"
GROUP_NAMES = ("f_close", "g_close", "oblique_close", "general")
STAGES = ("seed", "stage1", "stage2", "stage3", "stage4", "final")
DRAWS, BOOTSTRAP_SEED = 2000, 20261202301
ROLE = "NEW_DEVELOPMENT_VALIDATION_NOT_INDEPENDENT_CONFIRMATION"
SCHEMA = "knownK2_initial_jump_score_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            value.update(block)
    return value.hexdigest()


class Ledger:
    """Cache every opened input/source SHA and verify it again before publication."""
    def __init__(self):
        self.before = {}
        self.after = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        require(path.is_file(), f"missing input: {path}")
        key = str(path)
        if key not in self.before:
            self.before[key] = sha256(path)
        actual = self.before[key]
        if expected is not None:
            require(isinstance(expected, str) and actual == expected,
                    f"SHA256 binding mismatch: {path}")
        return actual

    def json(self, path):
        self.bind(path)
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        require(isinstance(value, dict), f"JSON object required: {path}")
        return value

    def npz(self, path):
        self.bind(path)
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

    def finish(self):
        self.after = {name: sha256(name) for name in self.before}
        require(self.after == self.before, "input/source changed during scoring")
        return dict(algorithm="SHA256", start=self.before.copy(), end=self.after.copy(),
                    unchanged=True)


def pair_arrays(points, truth):
    points, truth = np.asarray(points), np.asarray(truth)
    require(points.ndim == 3 and points.shape[1:] == (2, 2)
            and truth.shape == points.shape, "coordinates must both be [n,2,2]")
    require(points.dtype.kind in "fiu" and truth.dtype.kind in "fiu",
            "real numeric coordinates required")
    points, truth = points.astype(np.float64), truth.astype(np.float64)
    require(np.isfinite(points).all() and np.isfinite(truth).all(),
            "nonfinite coordinates")
    return points, truth


def hungarian2(cost):
    """Full minimum-sum 2x2 Hungarian, preserving SciPy's exact-tie choice."""
    cost = np.asarray(cost, dtype=np.float64)
    require(cost.ndim == 3 and cost.shape[1:] == (2, 2)
            and np.isfinite(cost).all(), "finite [n,2,2] cost required")
    diagonal = cost[:, 0, 0] + cost[:, 1, 1]
    crossed = cost[:, 0, 1] + cost[:, 1, 0]
    assignment = np.tile(np.array([0, 1], dtype=np.int8), (len(cost), 1))
    assignment[crossed < diagonal] = [1, 0]
    for row in np.flatnonzero(diagonal == crossed):
        i, j = linear_sum_assignment(cost[row])
        assignment[row, i] = j
    edges = np.take_along_axis(cost, assignment[:, :, None], axis=2)[:, :, 0]
    return assignment, edges


def strict_match(points, truth, tolerance):
    """Min-sum max-axis normalized Hungarian FIRST, then both edges <1.

    This deliberately does not search for any threshold-valid permutation.
    Tolerance is the shared [f,g] box for each record, not a target axis.
    """
    points, truth = pair_arrays(points, truth)
    tolerance = np.asarray(tolerance, dtype=np.float64)
    require(tolerance.shape == (len(points), 2) and np.isfinite(tolerance).all()
            and (tolerance > 0).all(), "positive finite [n,2] tolerance required")
    with np.errstate(over="ignore", invalid="ignore"):
        cost = np.max(np.abs(points[:, :, None] - truth[:, None])
                      / tolerance[:, None, None], axis=-1)
    assignment, edges = hungarian2(cost)
    return dict(success=(edges < 1.0).all(axis=1), assignment=assignment,
                assigned_error=edges, cost_matrix=cost)


def ordinary_match(points, truth):
    """Original Euclidean min-sum Hungarian, then distance<.05; always K=2."""
    points, truth = pair_arrays(points, truth)
    with np.errstate(over="ignore", invalid="ignore"):
        cost = np.linalg.norm((points[:, :, None] - truth[:, None])
                              / np.array([64.0, 256.0]), axis=-1)
    assignment, edges = hungarian2(cost)
    tp = (edges < 0.05).sum(axis=1).astype(np.int64)
    counts = np.stack((tp, 2 - tp, 2 - tp), axis=1)
    return dict(counts=counts, assignment=assignment, assigned_distance=edges)


def binary(values, name="success"):
    values = np.asarray(values)
    require(values.ndim == 1 and values.dtype.kind in "biu"
            and np.isin(values, [0, 1]).all(), f"{name} must be a binary vector")
    return values.astype(bool)


def paired_success(first, second, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """Paired ordinary record bootstrap of binary first-minus-second success.

    Explicit PCG64, no smoothing or stratified resampling. Each reported stratum
    gets this same prespecified seed; resamples stay within that stratum. Empty
    strata are retained with null statistics; a protection gate cannot pass them.
    """
    first, second = binary(first, "first"), binary(second, "second")
    require(first.shape == second.shape, "paired lengths differ")
    require(isinstance(draws, int) and not isinstance(draws, bool) and draws > 0,
            "positive integer draws required")
    delta = first.astype(np.int8) - second.astype(np.int8)
    values = np.empty(draws if len(delta) else 0, dtype=np.float64)
    if len(delta):
        rng = np.random.Generator(np.random.PCG64(seed))
        for start in range(0, draws, 64):
            stop = min(draws, start + 64)
            index = rng.integers(len(delta), size=(stop - start, len(delta)))
            values[start:stop] = delta[index].mean(axis=1)
    report = dict(n=len(delta), first_success=int(first.sum()),
                  second_success=int(second.sum()),
                  both_success=int((first & second).sum()),
                  rescued=int((first & ~second).sum()),
                  harmed=int((~first & second).sum()),
                  both_fail=int((~first & ~second).sum()),
                  difference=float(delta.mean()) if len(delta) else None,
                  ci95=np.quantile(values, [.025, .975]).tolist() if len(delta) else None,
                  draws=draws, seed=int(seed), bit_generator="PCG64",
                  method="paired_record_percentile", quantile_method="linear")
    return report, values


def strata(group, snr):
    group, snr = np.asarray(group), np.asarray(snr)
    require(group.ndim == snr.ndim == 1 and group.shape == snr.shape
            and group.dtype.kind in "iu" and np.isin(group, range(4)).all()
            and np.isfinite(snr).all(), "invalid geometry/SNR labels")
    masks = {"overall": np.ones(len(group), dtype=bool)}
    for g, name in enumerate(GROUP_NAMES):
        masks[f"geometry/{name}"] = group == g
    for name, mask in (("lt0", snr < 0), ("0_to_lt10", (snr >= 0) & (snr < 10)),
                       ("ge10", snr >= 10)):
        masks[f"snr/{name}"] = mask
    for g, name in enumerate(GROUP_NAMES):
        masks[f"geometry_high_snr/{name}"] = (group == g) & (snr >= 10)
    return masks


def protection_gate(strict_success, group, snr):
    """Prespecified mechanism and same-observation LS protection rules."""
    required = ("learned", "zero", "LS")
    success = {name: binary(strict_success[name], name) for name in required}
    masks = strata(group, snr)
    require(all(value.shape == masks["overall"].shape for value in success.values()),
            "success/label lengths differ")
    mechanism, _ = paired_success(success["learned"], success["zero"])
    mechanism_pass = mechanism["ci95"] is not None and mechanism["ci95"][0] > 0.0
    checks = {}
    for name, mask in masks.items():
        if name.startswith("snr/"):
            continue
        n = int(mask.sum())
        learned = int(success["learned"][mask].sum())
        ls = int(success["LS"][mask].sum())
        checks[name] = dict(n=n, learned_success=learned, LS_success=ls,
                            difference=(learned - ls) / n if n else None,
                            passed=bool(n and learned >= ls))
    ls_pass = all(row["passed"] for row in checks.values())
    decision = "ability_screen_pass" if mechanism_pass and ls_pass else (
        "mechanism_only" if mechanism_pass else "reject")
    return dict(decision=decision, mechanism_pass=bool(mechanism_pass),
                mechanism_rule="learned-minus-zero paired binary ci95 lower > 0",
                mechanism=mechanism, LS_protection_pass=bool(ls_pass),
                LS_rule="strict point rate >= LS overall, all four geometries and each geometry SNR>=10",
                LS_checks=checks, failing_LS_cells=[k for k, v in checks.items() if not v["passed"]],
                independent_confirmation=False, automatic_unknownK_integration=False,
                automatic_model_promotion=False, H0_evaluated=False, unknownK_evaluated=False)


def endpoint_costs(signals, points):
    """Independent linear amplitude solves at fixed coordinates; no location fit.

    rawRSS uses complex128 raw IQ and unnormalized atoms. The ridge objective
    uses unit-norm IQ/atoms and ridge1e-4, matching the physical objective's scale.
    These diagnostics do not change predictions or success criteria.
    """
    signals, points = np.asarray(signals), np.asarray(points, dtype=np.float64)
    require(signals.shape == (len(points), 128) and np.isfinite(signals).all(),
            "finite [n,128] IQ required for endpoint costs")
    t = (np.arange(128, dtype=np.float64) - 64) / 128
    raw_rss, ridge_cost = np.empty(len(points)), np.empty(len(points))
    for i, (x, p) in enumerate(zip(signals.astype(np.complex128), points)):
        atom = np.exp(2j * np.pi * (t[:, None] * p[None, :, 0]
                                   + .5 * t[:, None] ** 2 * p[None, :, 1]))
        amp = np.linalg.lstsq(atom, x, rcond=1e-10)[0]
        raw_rss[i] = float(np.sum(np.abs(x - atom @ amp) ** 2))
        norm = np.linalg.norm(x)
        require(norm > 0, "zero IQ norm")
        a, y = atom / np.sqrt(128.), x / norm
        c = np.linalg.solve(a.conj().T @ a + 1e-4 * np.eye(2), a.conj().T @ y)
        ridge_cost[i] = float(np.sum(np.abs(y - a @ c) ** 2)
                              + 1e-4 * np.sum(np.abs(c) ** 2))
    return dict(rawRSS=raw_rss, ridgecost=ridge_cost)


class _TensorPlaceholder:
    def __setstate__(self, state):
        pass


def _tensor_placeholder(*args, **kwargs):
    return _TensorPlaceholder()


class _CheckpointUnpickler(pickle.Unpickler):
    """Read scalar checkpoint metadata without importing torch or loading tensors."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in {
                "FloatStorage", "DoubleStorage", "HalfStorage", "BFloat16Storage",
                "LongStorage", "IntStorage", "ShortStorage", "CharStorage",
                "ByteStorage", "BoolStorage", "ComplexFloatStorage", "ComplexDoubleStorage"}:
            return _TensorPlaceholder
        if module == "torch._utils" and name in {
                "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3",
                "_rebuild_parameter", "_rebuild_parameter_with_state"}:
            return _tensor_placeholder
        raise pickle.UnpicklingError(f"unsupported checkpoint global: {module}.{name}")

    def persistent_load(self, identifier):
        if not isinstance(identifier, tuple) or not identifier or identifier[0] != "storage":
            raise pickle.UnpicklingError("unsupported checkpoint persistent identifier")
        return _TensorPlaceholder()


def checkpoint_metadata(path_or_stream):
    with zipfile.ZipFile(path_or_stream) as archive:
        names = [name for name in archive.namelist() if name.endswith("/data.pkl") or name == "data.pkl"]
        require(len(names) == 1, "one torch ZIP data.pkl required")
        value = _CheckpointUnpickler(io.BytesIO(archive.read(names[0]))).load()
    require(isinstance(value, dict), "checkpoint must be a mapping")
    require(type(value.get("epoch")) is int and value["epoch"] == 40,
            "checkpoint epoch must be 40")
    require(type(value.get("updates")) is int and value["updates"] == 2560,
            "checkpoint updates must be 2560")
    require(isinstance(value.get("model"), (dict, OrderedDict)), "checkpoint model mapping required")
    return dict(epoch=value["epoch"], updates=value["updates"],
                tensor_fields=len(value["model"]), reader="restricted ZIP pickle metadata, no torch/model")


def source_bindings(ledger, root, values):
    require(isinstance(values, dict), "source SHA mapping required")
    checked = {}
    for name, expected in values.items():
        # Source manifests from run.py are project-relative POSIX paths. Accept
        # native absolute paths too; never interpret a remote drive as local.
        require(isinstance(name, str), "source name must be a string")
        normalized = name.replace("\\", "/")
        path = Path(normalized)
        if not path.is_absolute():
            path = root / Path(*PurePosixPath(normalized).parts)
        checked[name] = ledger.bind(path, expected)
    return checked


def _binding(ledger, report, key, path, required=False):
    require(not required or key in report, f"missing sidecar binding: {key}")
    if key in report:
        ledger.bind(path, report[key])
        return True
    return False


def validate_provenance(ledger, root, study):
    """Bind the current run.py sidecars; ignore unrelated unknown metadata keys."""
    protocol_path = root / "rerun" / NAME / "protocol.json"
    protocol = ledger.json(protocol_path)
    require(protocol["training"]["epochs"] == 40 and protocol["training"]["updates"] == 2560,
            "protocol is not final40/2560")
    require(protocol["training"]["checkpoint"] == "Final epoch40 only", "wrong checkpoint rule")
    pre = ledger.json(study / "preflight/report.json")
    train = ledger.json(study / "training/done.json")
    require(pre.get("status") == "passed" and train.get("status") == "complete",
            "preflight/training are not complete")
    require(type(train.get("final_epoch")) is int and train["final_epoch"] == 40
            and type(train.get("updates")) is int and train["updates"] == 2560,
            "training sidecar is not final40/2560")
    _binding(ledger, pre, "protocol_sha256", protocol_path, True)
    _binding(ledger, pre, "zero_control_sha256", study / "preflight/zero_control.npz", True)
    _binding(ledger, train, "validation_sha256", study / "training/validation_final.npz", True)
    _binding(ledger, train, "checkpoint_sha256", study / "training/final_state.pth", True)
    if "n_validation" in pre:
        require(type(pre["n_validation"]) is int and pre["n_validation"] > 0,
                "invalid preflight validation count")
    source_reports = {}
    for name, report in (("preflight", pre), ("training", train)):
        require(isinstance(report.get("source_sha256"), dict) and report["source_sha256"],
                f"missing {name} source closure")
        source_reports[name] = source_bindings(ledger, root, report["source_sha256"])
    require(pre.get("source_sha256") == train.get("source_sha256"),
            "preflight/training source closures differ")
    if "initial_state_sha256" in pre and "initial_state_sha256" in train:
        require(pre["initial_state_sha256"] == train["initial_state_sha256"],
                "training initial state differs from preflight")
    cached = None
    if "query_done_sha256" in pre or (study / "cache/done.json").is_file():
        _binding(ledger, pre, "query_done_sha256", study / "cache/done.json")
        cached = ledger.json(study / "cache/done.json")
        require(cached.get("status") == "complete", "query cache not complete")
        rows = [row for row in cached.get("groups", []) if row.get("split") == "validation"]
        require(len(rows) == 1, "cache must bind exactly one validation split")
        _binding(ledger, rows[0], "data_sha256", study / "data/validation.npz", True)
        _binding(ledger, rows[0], "output_sha256", study / "cache/validation.npz", True)
        _binding(ledger, cached, "protocol_sha256", protocol_path)
        for key, filename in (("input_audit_sha256", "input_audit.json"),
                              ("disjointness_sha256", "historical_disjointness.json")):
            _binding(ledger, cached, key, study / filename)
        if "source_sha256" in cached:
            source_reports["cache"] = source_bindings(ledger, root, cached["source_sha256"])
    # Portable data metadata uses the cached actual validation SHA. No absolute
    # generator path or undocumented metadata field is needed to validate it.
    metadata_checks = {}
    for relative in ("data/metadata.json", "input_audit.json", "historical_disjointness.json"):
        path = study / relative
        if not path.is_file():
            continue
        report = ledger.json(path)
        claimed = None
        if relative == "data/metadata.json":
            claimed = report.get("splits", {}).get("validation", {}).get("sha256")
        elif relative == "input_audit.json":
            claimed = report.get("datasets", {}).get("validation", {}).get("sha256")
        else:
            claimed = report.get("new_data_sha256", {}).get("validation")
        if claimed is not None:
            ledger.bind(study / "data/validation.npz", claimed)
        metadata_checks[relative] = dict(validation_hash_checked=claimed is not None)
    ls_sidecars = {}
    for relative in ("evaluation/ls_validation.json", "evaluation/done.json"):
        path = study / relative
        if not path.is_file():
            continue
        report = ledger.json(path)
        if "status" in report:
            require(report["status"] in ("complete", "passed"), "LS sidecar is not complete")
        checks = []
        for key in ("output_sha256", "ls_validation_sha256"):
            if _binding(ledger, report, key, study / "evaluation/ls_validation.npz"):
                checks.append(key)
        for key in ("data_sha256", "input_sha256", "validation_data_sha256"):
            if _binding(ledger, report, key, study / "data/validation.npz"):
                checks.append(key)
        for key in ("source_sha256", "sources_sha256"):
            if key in report and isinstance(report[key], dict):
                source_bindings(ledger, root, report[key]); checks.append(key)
        _binding(ledger, report, "protocol_sha256", protocol_path)
        ls_sidecars[relative] = dict(checked_fields=checks, supplied=report)
    ck = checkpoint_metadata(study / "training/final_state.pth")
    return dict(checkpoint=ck, preflight=pre, training=train, query_cache=cached,
                source_closures=source_reports, metadata_checks=metadata_checks,
                LS_sidecars=ls_sidecars), protocol


def validate_labels(data):
    for key in ("truth", "tolerance", "group", "snr"):
        require(key in data, f"missing validation label: {key}")
    truth = np.asarray(data["truth"])
    require(truth.ndim == 3 and truth.shape[1:] == (2, 2) and len(truth) > 0,
            "nonempty truth[n,2,2] required")
    strict_match(truth, truth, data["tolerance"])
    require(np.asarray(data["group"]).shape == np.asarray(data["snr"]).shape == (len(truth),),
            "invalid label lengths")
    strata(data["group"], data["snr"])
    if "k" in data:
        require(np.asarray(data["k"]).shape == (len(truth),) and np.all(data["k"] == 2),
                "all validation records must have K=2")
    return len(truth)


def validate_arm(arrays, n, name):
    for key in STAGES + ("guards",):
        require(key in arrays, f"{name}: missing {key}")
    for key in STAGES:
        pair_arrays(arrays[key], np.zeros((n, 2, 2)))
    guards = np.asarray(arrays["guards"])
    require(guards.shape == (n, 4) and guards.dtype.kind in "iu"
            and np.isin(guards, range(4)).all(), f"{name}: guards must be integer[n,4] in 0..3")
    require(np.array_equal(arrays["stage4"], arrays["final"]),
            f"{name}: final differs from stage4")


def pooled(counts):
    tp, fp, fn = np.asarray(counts, dtype=np.int64).sum(axis=0).tolist()
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def evaluate(data, zero, learned, ls):
    """Pure numerical evaluation; return JSON-compatible summary and NPZ arrays."""
    n = validate_labels(data)
    validate_arm(zero, n, "zero"); validate_arm(learned, n, "learned")
    for key in ("initial2", "parameters"):
        require(key in ls, f"LS: missing {key}")
        pair_arrays(ls[key], data["truth"])
    masks = strata(data["group"], data["snr"])
    records = dict(record_index=np.arange(n, dtype=np.int64), truth=np.asarray(data["truth"]),
                   tolerance=np.asarray(data["tolerance"]), group=np.asarray(data["group"]),
                   snr=np.asarray(data["snr"]), stratum_names=np.asarray(list(masks)),
                   stratum_masks=np.stack(list(masks.values())))
    for key in ("axis", "record_c64_sha256", "record_c128_sha256", "truth_sha256"):
        if key in data:
            records[key] = np.asarray(data[key])
    endpoints = {}
    for name, arrays in (("zero", zero), ("learned", learned)):
        records[f"{name}/guards"] = arrays["guards"]
        for field, array in arrays.items():
            records[f"input/{name}/{field}"] = array
        for stage in STAGES:
            endpoints[f"{name}/{stage}"] = arrays[stage]
    for key, array in ls.items():
        records[f"input/LS/{key}"] = array
    endpoints.update({"LS/initial2": ls["initial2"], "LS/final": ls["parameters"]})
    methods, metrics = {}, {}
    for name, points in endpoints.items():
        strict = strict_match(points, data["truth"], data["tolerance"])
        ordinary = ordinary_match(points, data["truth"])
        metrics[name] = dict(strict=strict, ordinary=ordinary)
        for key, array in strict.items():
            records[f"{name}/strict_{key}"] = array
        for key, array in ordinary.items():
            records[f"{name}/ordinary_{key}"] = array
        costs = endpoint_costs(data["signals"], points) if "signals" in data else {}
        for key, array in costs.items():
            records[f"{name}/{key}"] = array
        methods[name] = {}
        for cell, mask in masks.items():
            count = int(mask.sum()); success = strict["success"][mask]
            report = dict(n=count, strict_success=int(success.sum()),
                          strict_rate=float(success.mean()) if count else None,
                          ordinary=pooled(ordinary["counts"][mask]))
            if costs:
                report["fixed_endpoint_costs"] = {}
                for subset, selected in (("all", mask), ("success", mask & strict["success"]),
                                         ("failed", mask & ~strict["success"])):
                    report["fixed_endpoint_costs"][subset] = dict(n=int(selected.sum()), **{
                        key: dict(mean=float(value[selected].mean()),
                                  median=float(np.median(value[selected]))) if selected.any() else None
                        for key, value in costs.items()})
            methods[name][cell] = report
    comparisons = {}
    pairs = {"learned_minus_zero": ("learned/final", "zero/final"),
             "learned_minus_LS": ("learned/final", "LS/final"),
             "zero_minus_LS": ("zero/final", "LS/final")}
    for comparison, (a, b) in pairs.items():
        first, second = metrics[a]["strict"]["success"], metrics[b]["strict"]["success"]
        delta = first.astype(np.int8) - second.astype(np.int8)
        records[f"paired/{comparison}/delta"] = delta
        records[f"paired/{comparison}/rescued"] = (delta == 1)
        records[f"paired/{comparison}/harmed"] = (delta == -1)
        comparisons[comparison] = {}
        for cell, mask in masks.items():
            result, resampled = paired_success(first[mask], second[mask])
            comparisons[comparison][cell] = result
            records[f"bootstrap/{comparison}/{cell}"] = resampled
    final = {name: metrics[f"{name}/final"]["strict"]["success"] for name in ("zero", "learned", "LS")}
    gate = protection_gate(final, data["group"], data["snr"])
    return dict(n=n, data_role=ROLE, independent_confirmation=False,
                methods=methods, paired_success=comparisons, gate=gate,
                bootstrap=dict(draws=DRAWS, seed=BOOTSTRAP_SEED, bit_generator="PCG64",
                               unit="record", outcome="binary strict success difference",
                               ci="95% percentile, linear quantiles, no smoothing",
                               strata="each population resampled separately with same prespecified seed"),
                definitions=dict(strict="2x2 minsum Hungarian of max(abs(delta)/per-record[f,g]tol), both assigned edges strictly <1",
                                 ordinary="2x2 minsum Euclidean Hungarian after /[64,256], TP edge distance strictly <0.05, FP=FN=2-TP",
                                 no_exists_replacement=True,
                                 LS_initial2="saved original path: fit first coarse, coarse residual second, fit K2; no rerun here",
                                 LS_final="saved refine_pair_multistart output",
                                 endpoint_costs="independent NumPy linear amplitudes at fixed endpoints; rawRSS raw IQ; ridgecost unit IQ/atoms, ridge1e-4")), records


def markdown(summary):
    methods, pairs, gate = summary["methods"], summary["paired_success"], summary["gate"]
    lines = ["# K2 initial-jump development ability screen", "", f"Decision: **{gate['decision']}**.", "",
             "New development validation only; this is not independent confirmation. "
             "Given K=2, exactly two outputs per method. H0 and unknown-K were not evaluated. "
             "No automatic integration or model promotion is authorized by this report.", "",
             "Strict success first minimizes the full 2×2 max-axis/tolerance cost with Hungarian assignment, "
             "then requires both assigned edges <1. Ordinary TP separately uses the original min-sum "
             "Euclidean Hungarian after /[64,256], with assigned distance <.05; FP=FN=2−TP.", "",
             "| Population | N | Zero strict | Learned strict | LS strict | Learned−zero [95% CI] | Rescued / harmed | Learned−LS [95% CI] | Rescued / harmed |",
             "|---|---:|---:|---:|---:|---|---:|---|---:|"]
    def interval(row):
        if row["difference"] is None:
            return "unavailable (empty)"
        lo, hi = row["ci95"]
        return f"{row['difference']:+.6f} [{lo:+.6f}, {hi:+.6f}]"
    for cell in methods["learned/final"]:
        rows = [methods[f"{name}/final"][cell] for name in ("zero", "learned", "LS")]
        a, b = pairs["learned_minus_zero"][cell], pairs["learned_minus_LS"][cell]
        lines.append(f"| {cell} | {rows[0]['n']} | {rows[0]['strict_success']} | {rows[1]['strict_success']} | "
                     f"{rows[2]['strict_success']} | {interval(a)} | {a['rescued']} / {a['harmed']} | "
                     f"{interval(b)} | {b['rescued']} / {b['harmed']} |")
    lines.extend(["", "| Final endpoint | TP | FP | FN | Precision | Recall | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name in ("zero", "learned", "LS"):
        row = methods[f"{name}/final"]["overall"]["ordinary"]
        lines.append(f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.6f} | {row['recall']:.6f} | {row['f1']:.6f} |")
    lines.extend(["", f"Mechanism gate: {gate['mechanism_pass']} (paired CI lower >0). "
                  f"LS protection gate: {gate['LS_protection_pass']} (overall, four geometries and their SNR≥10 subsets).",
                  "Failing LS cells: " + (", ".join(gate["failing_LS_cells"]) or "none") + ".", "",
                  f"Bootstrap: {DRAWS} paired record resamples, explicit PCG64 seed {BOOTSTRAP_SEED}, "
                  "binary success differences, percentile 95% CI, no smoothing. Every stratum is retained; "
                  "empty protection cells fail the gate.", "",
                  "All zero/learned seeds, stages 1–4, final coordinates and guards, LS initial2/final "
                  "and optional arrays, assignments, costs, per-record successes, TP/FP/FN, rescued/harmed flags "
                  "and every bootstrap distribution are retained in records.npz. summary.json also reports "
                  "all endpoints in every population and all three final paired comparisons.", "",
                  "Checkpoint: actual ZIP metadata epoch=40, updates=2560, checked without importing torch "
                  "or constructing a model. Input/source SHA256 was locked before evaluation and rechecked "
                  "before publication. Producer sidecar bindings and the complete scoring source closure "
                  "are retained in summary.json.", ""])
    return "\n".join(lines)


def resolve_paths(root=None, study=None):
    root = Path(root).resolve() if root is not None else ROOT
    study = Path(study) if study is not None else root / "results" / NAME
    if not study.is_absolute():
        study = root / study
    return root, study.resolve()


def run(root=None, study=None):
    root, study = resolve_paths(root, study)
    destination = study / "score"
    if destination.exists():
        raise FileExistsError(f"refuse existing score destination: {destination}")
    ledger = Ledger()
    scoring_sources = {}
    for filename in ("score.py", "test_score.py"):
        path = HERE / filename
        scoring_sources[str(path)] = ledger.bind(path)
    # Lock the named producer source files independently of producer manifests.
    producer_sources = {}
    for filename in ("model.py", "protocol.json", "run.py", "data.py", "test_data.py"):
        path = root / "rerun" / NAME / filename
        producer_sources[str(path)] = ledger.bind(path)
    for relative in ("data/validation.npz", "preflight/zero_control.npz",
                     "training/validation_final.npz", "evaluation/ls_validation.npz"):
        ledger.bind(study / relative)
    provenance, protocol = validate_provenance(ledger, root, study)
    data = ledger.npz(study / "data/validation.npz")
    zero = ledger.npz(study / "preflight/zero_control.npz")
    learned = ledger.npz(study / "training/validation_final.npz")
    ls = ledger.npz(study / "evaluation/ls_validation.npz")
    summary, records = evaluate(data, zero, learned, ls)
    if "n_validation" in provenance["preflight"]:
        require(summary["n"] == provenance["preflight"]["n_validation"], "preflight record count mismatch")
    cached = provenance["query_cache"]
    if cached is not None:
        initial = ledger.npz(study / "cache/validation.npz").get("initial")
        require(initial is not None and initial.shape == (summary["n"], 10, 2), "invalid cached initial")
        require(np.array_equal(initial[:, :2], zero["seed"]), "zero seed differs from frozen initial proposals")
    summary.update(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
                   root=str(root), study=str(study), cpu_only=True, training_performed=False,
                   nonlinear_fits_performed=0, protocol=protocol, provenance=provenance,
                   source_sha256=dict(scoring=scoring_sources, producer=producer_sources),
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    scipy=sys.modules["scipy"].__version__),
                   records_schema={key: dict(shape=list(value.shape), dtype=str(value.dtype))
                                   for key, value in records.items()})
    summary["input_integrity"] = ledger.finish()
    # Publish only after all validation succeeds, with exclusive directory/files.
    destination.mkdir(parents=True, exist_ok=False)
    npz_path = destination / "records.npz"
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, **records)
    summary["records_sha256"] = sha256(npz_path)
    result_path = destination / "RESULT.md"
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown(summary))
    summary["result_sha256"] = sha256(result_path)
    # Catch a source/input change during output compression as well.
    summary["input_integrity"] = ledger.finish()
    with (destination / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="project root; default score.py parents[2]")
    parser.add_argument("--study", type=Path, help="study directory; relative to root, default results/k2_initial_jump_20261202")
    args = parser.parse_args()
    result = run(args.root, args.study)
    print(json.dumps(dict(status="complete", n=result["n"], decision=result["gate"]["decision"],
                          output=str(Path(result["study"]) / "score")), ensure_ascii=False))


if __name__ == "__main__":
    main()
