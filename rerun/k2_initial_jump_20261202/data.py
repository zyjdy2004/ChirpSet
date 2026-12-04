"""Finite, fresh known-K2 development data for one initial jump + four refinements.

No training or model code is imported. All outputs are new files. Existing output
roots are refused, including empty directories. Historical de-duplication is a
separate parent task; this module checks the two newly generated splits only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUT = ROOT / "TSP_review" / "k2_initial_jump_20261202" / "data"
GROUP_NAMES = ("f_close", "g_close", "oblique_close", "general")
SPLITS = (("train", 4096, 20261202101), ("validation", 512, 20261202102))
T = (np.arange(128, dtype=np.float64) - 64.0) / 128.0
CAP = np.array([0.5, 2.0], dtype=np.float64)
HASH_FIELDS = (
    "record_c64_sha256", "record_c128_sha256", "clean_c64_sha256",
    "clean_c128_sha256", "truth_sha256",
)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash_rows(values: np.ndarray, dtype: str) -> np.ndarray:
    """SHA of each C-order row after explicit little-endian conversion."""
    return np.asarray([
        hashlib.sha256(np.ascontiguousarray(row, dtype=dtype).tobytes()).hexdigest()
        for row in values
    ], dtype="U64")


def truth_hashes(truth: np.ndarray) -> np.ndarray:
    """Canonical unordered geometry, independent of target permutation."""
    canonical = np.empty_like(truth, dtype=np.float64)
    for i, row in enumerate(truth):
        order = np.lexsort((row[:, 1], row[:, 0]))
        canonical[i] = row[order]
    return _hash_rows(canonical, "<f8")


def truth_labels(truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Truth-only labels; never include these in network input features.

    f wins an exact scaled-gap tie. Only the dominant coordinate is shrunk.
    The shared per-record box then has truth-to-truth max gap / tolerance >= 3.
    """
    gaps = np.abs(truth[:, 1] - truth[:, 0])
    dominant = np.argmax(gaps / np.array([1.0, 4.0]), axis=1)
    tolerance = np.tile(CAP, (len(truth), 1))
    rows = np.arange(len(truth))
    tolerance[rows, dominant] = np.minimum(CAP[dominant], gaps[rows, dominant] / 3.0)
    return np.asarray(["f", "g"], dtype="U1")[dominant], tolerance


def synthesize(truth: np.ndarray, amplitudes: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Complex chirp: A exp(i phi + 2 pi i [f t + g t^2 / 2])."""
    phase = (
        2j * np.pi * (
            truth[:, :, 0, None] * T + 0.5 * truth[:, :, 1, None] * T * T
        )
        + 1j * phases[:, :, None]
    )
    return np.sum(amplitudes[:, :, None] * np.exp(phase), axis=1, dtype=np.complex128)


def _loguniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _new_sign(rng: np.random.Generator) -> float:
    return -1.0 if int(rng.integers(0, 2)) == 0 else 1.0


def generate(n: int, seed: int) -> tuple[dict[str, np.ndarray], dict]:
    """Generate balanced shuffled records using a private, explicit PCG64 RNG."""
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or n % 4:
        raise ValueError("n must be a positive integer divisible by four")
    rng = np.random.Generator(np.random.PCG64(seed))
    initial = deepcopy(rng.bit_generator.state)
    group = np.repeat(np.arange(4, dtype=np.int64), n // 4)
    rng.shuffle(group)
    truth = np.empty((n, 2, 2), dtype=np.float64)
    amplitudes = np.empty((n, 2), dtype=np.float64)
    phases = np.empty((n, 2), dtype=np.float64)
    snr = np.empty(n, dtype=np.float64)
    noise_standard = np.empty((n, 128), dtype=np.complex128)
    swap = np.empty(n, dtype=np.bool_)
    general_rejections = 0

    for i, kind in enumerate(group):
        if kind == 3:
            # This rejection only removes geometric overlap; never clip positions.
            while True:
                positions = rng.uniform([-28.0, -56.0], [28.0, 56.0], (2, 2))
                scaled_gap = np.max(np.abs(positions[1] - positions[0]) / [1.0, 4.0])
                if scaled_gap >= 0.25:
                    break
                general_rejections += 1
        else:
            midpoint = rng.uniform([-24.0, -42.0], [24.0, 42.0])
            if kind == 0:
                delta = np.array([_new_sign(rng) * _loguniform(rng, 0.25, 3.0), 0.0])
            elif kind == 1:
                delta = np.array([0.0, _new_sign(rng) * _loguniform(rng, 1.0, 16.0)])
            else:
                radius = _loguniform(rng, 0.5, 4.0)
                angle = rng.uniform(-np.pi, np.pi)
                delta = np.array([radius * np.cos(angle), 4.0 * radius * np.sin(angle)])
            positions = np.stack((midpoint - delta / 2.0, midpoint + delta / 2.0))
        amplitude = rng.uniform(0.7, 1.0, 2)
        phase = rng.uniform(-np.pi, np.pi, 2)
        snr[i] = rng.uniform(-15.0, 30.0)
        noise_standard[i] = (rng.normal(size=128) + 1j * rng.normal(size=128)) / np.sqrt(2.0)
        swap[i] = bool(rng.integers(0, 2))
        if swap[i]:
            positions = positions[::-1]
            amplitude = amplitude[::-1]
            phase = phase[::-1]
        truth[i], amplitudes[i], phases[i] = positions, amplitude, phase

    clean = synthesize(truth, amplitudes, phases)
    clean_power = np.mean(np.abs(clean) ** 2, axis=1, dtype=np.float64)
    noise_power = clean_power / np.power(10.0, snr / 10.0)
    signals = clean + np.sqrt(noise_power[:, None]) * noise_standard
    axis, tolerance = truth_labels(truth)
    arrays = dict(
        signals=np.asarray(signals, dtype=np.complex128),
        clean=np.asarray(clean, dtype=np.complex128),
        truth=truth,
        k=np.full(n, 2, dtype=np.int64),
        amplitudes=amplitudes,
        phases=phases,
        noise_standard=noise_standard,
        noise_power=noise_power,
        snr=snr,
        group=group,
        axis=axis,
        tolerance=tolerance,
        swap=swap,
        t=T.copy(),
        group_names=np.asarray(GROUP_NAMES, dtype="U13"),
    )
    arrays.update(
        record_c64_sha256=_hash_rows(signals, "<c8"),
        record_c128_sha256=_hash_rows(signals, "<c16"),
        clean_c64_sha256=_hash_rows(clean, "<c8"),
        clean_c128_sha256=_hash_rows(clean, "<c16"),
        truth_sha256=truth_hashes(truth),
    )
    rng_info = dict(
        seed=int(seed), bit_generator="PCG64", initial=initial,
        final=deepcopy(rng.bit_generator.state),
        draw_order=(
            "shuffle balanced group IDs; per record: geometry (including general rejection), "
            "amplitudes, phases, SNR, noise real/imag normals, target swap"
        ),
        general_geometry_rejections=general_rejections,
    )
    validate(arrays, n)
    return arrays, rng_info


def validate(arrays: dict[str, np.ndarray], n: int) -> None:
    """Fail closed on invalid or duplicate records before any output is created."""
    exact_shapes = {
        "signals": (n, 128), "clean": (n, 128), "truth": (n, 2, 2), "k": (n,),
        "amplitudes": (n, 2), "phases": (n, 2), "noise_standard": (n, 128),
        "noise_power": (n,), "snr": (n,), "group": (n,), "axis": (n,),
        "tolerance": (n, 2), "swap": (n,), "t": (128,), "group_names": (4,),
        **{name: (n,) for name in HASH_FIELDS},
    }
    if set(arrays) != set(exact_shapes):
        raise ValueError("dataset field contract differs")
    for name, shape in exact_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"invalid shape for {name}: {arrays[name].shape}")
        if arrays[name].dtype.kind not in "US" and not np.isfinite(arrays[name]).all():
            raise ValueError(f"non-finite field: {name}")
    if not np.all(arrays["k"] == 2):
        raise ValueError("known-K2 record has incorrect k")
    if not np.array_equal(np.bincount(arrays["group"], minlength=4), np.full(4, n // 4)):
        raise ValueError("unbalanced groups")
    if np.any(np.abs(arrays["truth"]) > [28.0, 56.0]):
        raise ValueError("truth outside global sampling bounds")
    if not np.all(arrays["noise_power"] > 0.0) or not np.all(arrays["tolerance"] > 0.0):
        raise ValueError("non-positive noise power or tolerance")
    expected_axis, expected_tolerance = truth_labels(arrays["truth"])
    if not np.array_equal(expected_axis, arrays["axis"]) or not np.array_equal(expected_tolerance, arrays["tolerance"]):
        raise ValueError("truth-derived labels differ")
    separation = np.max(np.abs(arrays["truth"][:, 1] - arrays["truth"][:, 0]) / arrays["tolerance"], axis=1)
    if np.any(separation < 3.0 - 2e-14):
        raise ValueError("strict truth-box separation below three")
    for name in HASH_FIELDS:
        if len(set(arrays[name].tolist())) != n:
            raise ValueError(f"duplicate hash: {name}")


def field_contract(n: int) -> dict:
    return {
        "signals": dict(shape=[n, 128], dtype="complex128", role="network observation", definition="clean + sqrt(noise_power) * noise_standard"),
        "clean": dict(shape=[n, 128], dtype="complex128", role="audit only", definition="sum_j A_j exp(i phi_j + 2 pi i (f_j t + g_j t^2/2))"),
        "truth": dict(shape=[n, 2, 2], dtype="float64", role="supervision only", coordinates=["f", "g"], order="randomly swapped per record, with amplitudes and phases"),
        "k": dict(shape=[n], dtype="int64", role="known-count metadata", definition="constant 2"),
        "amplitudes": dict(shape=[n, 2], dtype="float64", role="audit/supervision only", distribution="iid Uniform[0.7,1.0)"),
        "phases": dict(shape=[n, 2], dtype="float64", role="audit/supervision only", distribution="iid Uniform[-pi,pi)"),
        "noise_standard": dict(shape=[n, 128], dtype="complex128", role="audit only", definition="(iid N(0,1) + i iid N(0,1)) / sqrt(2)"),
        "noise_power": dict(shape=[n], dtype="float64", role="audit only", definition="mean(abs(clean)^2) / 10^(snr/10); expected noise sample power, not realized noise power"),
        "snr": dict(shape=[n], dtype="float64", role="stratification/audit only", units="dB", distribution="Uniform[-15,30)"),
        "group": dict(shape=[n], dtype="int64", role="stratification only", definition="0=f_close, 1=g_close, 2=oblique_close, 3=general; balanced then shuffled"),
        "axis": dict(shape=[n], dtype="<U1", role="truth-only supervision, never network input", definition="argmax of actual abs(truth[1]-truth[0])/[1,4]; exact tie => f"),
        "tolerance": dict(shape=[n, 2], dtype="float64", role="truth-only scoring/supervision, never network input", definition="start [0.5,2]; on dominant axis only, min(cap,actual_axis_gap/3)", invariant="max(abs(truth[1]-truth[0])/tolerance) >= 3 up to floating roundoff"),
        "swap": dict(shape=[n], dtype="bool", role="audit only", definition="independent Bernoulli(0.5), applied to targets/amplitudes/phases together"),
        "t": dict(shape=[128], dtype="float64", role="fixed sampling grid", definition="(arange(128)-64)/128"),
        "group_names": dict(shape=[4], dtype="<U13", role="group label lookup", values=list(GROUP_NAMES)),
        **{
            name: dict(shape=[n], dtype="<U64", role="integrity/de-duplication only", definition=(
                "SHA256 of lexicographically sorted truth targets, little-endian float64 C bytes"
                if name == "truth_sha256" else
                "SHA256 of row C bytes after little-endian " + (
                    "complex64" if "c64" in name else "complex128"
                ) + " conversion; source=" + ("clean" if name.startswith("clean") else "signals")
            ))
            for name in HASH_FIELDS
        },
    }


def field_statistics(arrays: dict[str, np.ndarray]) -> dict:
    stats = {}
    for name, array in arrays.items():
        item = dict(dtype=str(array.dtype), dtype_str=array.dtype.str, shape=list(array.shape), elements=int(array.size))
        if array.dtype.kind == "c":
            item.update(
                finite=bool(np.isfinite(array).all()),
                real_min=float(array.real.min()), real_max=float(array.real.max()),
                imag_min=float(array.imag.min()), imag_max=float(array.imag.max()),
                mean_abs_squared=float(np.mean(np.abs(array) ** 2)),
            )
        elif array.dtype.kind in "fi":
            item.update(finite=bool(np.isfinite(array).all()), min=float(array.min()), max=float(array.max()), mean=float(array.mean()))
        elif array.dtype.kind == "b":
            item.update(true_count=int(array.sum()), false_count=int(array.size - array.sum()))
        else:
            unique, counts = np.unique(array, return_counts=True)
            item["unique_count"] = int(len(unique))
            if name not in HASH_FIELDS:
                item["counts"] = {str(key): int(value) for key, value in zip(unique, counts)}
        stats[name] = item
    return stats


def write_npz_new(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a deterministic npz with fixed ZIP timestamps, refusing overwrite."""
    with Path(path).open("xb") as stream:
        with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 0
                archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def write_json_new(path: Path, value: dict) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(out: Path = DEFAULT_OUT) -> dict:
    """Generate the fixed finite bank; reserve a completely absent output root."""
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"refuse existing output root: {out}")
    source_paths = (HERE / "data.py", HERE / "test_data.py")
    sources = {str(path): digest(path) for path in source_paths}
    banks, states = {}, {}
    for name, n, seed in SPLITS:
        banks[name], states[name] = generate(n, seed)
    split_uniqueness = {}
    for name in HASH_FIELDS:
        train_set = set(banks["train"][name].tolist())
        val_set = set(banks["validation"][name].tolist())
        overlap = train_set.intersection(val_set)
        if overlap:
            raise ValueError(f"train/validation duplicate: {name}")
        split_uniqueness[name] = dict(train_unique=len(train_set), validation_unique=len(val_set), intersection=len(overlap), union_unique=len(train_set | val_set))
    if any(digest(Path(path)) != expected for path, expected in sources.items()):
        raise RuntimeError("source changed during data generation")

    # mkdir(exist_ok=False) and all exclusive file opens also reject concurrent creation.
    out.mkdir(parents=True, exist_ok=False)
    splits = {}
    for name, n, seed in SPLITS:
        path = out / f"{name}.npz"
        write_npz_new(path, banks[name])
        gaps = np.abs(banks[name]["truth"][:, 1] - banks[name]["truth"][:, 0])
        splits[name] = dict(
            path=str(path), sha256=digest(path), bytes=path.stat().st_size,
            n=n, seed=seed,
            role="NEW_DEVELOPMENT_TRAIN_NOT_CONFIRMATION" if name == "train" else "NEW_DEVELOPMENT_VALIDATION_NOT_CONFIRMATION",
            group_counts={label: int(np.sum(banks[name]["group"] == i)) for i, label in enumerate(GROUP_NAMES)},
            rng=states[name], fields=field_contract(n), statistics=field_statistics(banks[name]),
            strict_truth_box_separation_min=float(np.max(gaps / banks[name]["tolerance"], axis=1).min()),
        )
    metadata = dict(
        status="complete", schema="knownK2_initial_jump_development_v1",
        objective="Finite knownK2 capability screen for one learned joint initial jump followed by the existing four coherent refinement steps",
        data_role="NEW_DEVELOPMENT_ONLY_NOT_INDEPENDENT_CONFIRMATION",
        execution_scope="CPU data generation only; no training, no GPU, no old file modifications",
        historical_deduplication=dict(status="PENDING_PARENT_HASH_INDEX_CHECK", scope="Only the two new splits are checked here. No historical/confirmation files were opened."),
        generator=dict(path=str(HERE / "data.py"), sha256=sources[str(HERE / "data.py")], rng="numpy.random.Generator(numpy.random.PCG64(seed))"),
        sources=sources, environment=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform()),
        group_sampling=dict(
            order="four equal groups, IDs randomly shuffled before per-record draws",
            f_close=dict(midpoint_uniform=[[-24.0, 24.0], [-42.0, 42.0]], delta_f="random sign * loguniform(0.25,3)", delta_g=0),
            g_close=dict(midpoint_uniform=[[-24.0, 24.0], [-42.0, 42.0]], delta_f=0, delta_g="random sign * loguniform(1,16)"),
            oblique_close=dict(midpoint_uniform=[[-24.0, 24.0], [-42.0, 42.0]], scaled_radius="loguniform(0.5,4)", angle="Uniform[-pi,pi)", delta="[r*cos(angle),4*r*sin(angle)]"),
            general=dict(positions="two iid positions Uniform[-28,28) x [-56,56)", rejection="redraw both positions iff max(abs(delta_f),abs(delta_g)/4) < 0.25", rejection_purpose="remove geometric overlap only", clipping=False),
            close_positions="midpoint +/- delta/2; no clipping",
        ),
        truth_labels=dict(axis="actual truth gap dominant under max(abs(df),abs(dg)/4); exact scaled tie => f", tolerance="caps [0.5,2]; shrink only dominant axis to min(cap,actual_gap/3)", per_record_box_separation="max(abs(truth[1]-truth[0])/tolerance) >= 3 within float64 roundoff", input_restriction="truth, axis and tolerance are supervision/scoring labels and must not enter the neural network"),
        uniqueness=split_uniqueness, splits=splits,
        deterministic_archive="Sorted .npy entries; fixed ZIP timestamp 1980-01-01; deflate level 6. Numeric reproducibility is for recorded Python/NumPy environment.",
    )
    meta_path = out / "metadata.json"
    write_json_new(meta_path, metadata)
    manifest = dict(
        algorithm="SHA256", scope="all generated data artifacts except this manifest; source hashes are metadata-bound",
        files={str(out / name): digest(out / name) for name in ("train.npz", "validation.npz", "metadata.json")},
        sources=sources,
    )
    write_json_new(out / "SHA256SUMS.json", manifest)
    for path, expected in sources.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f"source changed: {path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    metadata = prepare(args.out)
    print(json.dumps(dict(status=metadata["status"], out=str(args.out.resolve()), files={name: dict(n=value["n"], sha256=value["sha256"]) for name, value in metadata["splits"].items()}), indent=2))


if __name__ == "__main__":
    main()
