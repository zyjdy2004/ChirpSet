"""Train and evaluate a known-two-component set regressor on demodulated IQ."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.fft import fft
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from rerun.k2_initial_jump_20261202 import data, score

AREA = Path(os.environ.get("LFRFT_STUDY", ROOT / "TSP_review/k2_initial_jump_20261202"))
PROTOCOL = HERE / "demod_set_protocol.json"
T = data.T
G = np.arange(-56, 57, 2)
DECHIRP = np.exp(-1j * np.pi * G[:, None] * T**2).astype(np.complex64)
FREQ = np.arange(-56, 57) / 2


def coarse_peak(x):
    spectrum = fft(x[:, None] * DECHIRP, n=256, axis=-1)
    power = np.abs(spectrum[:, :, np.arange(-56, 57)]) ** 2
    gi, fi = np.unravel_index(power.reshape(len(x), -1).argmax(1), power.shape[1:])
    rows = np.arange(len(x))
    center = power[rows, gi, fi]

    def offset(left, right, interior):
        curvature = 2 * center - left - right
        return np.clip(np.where(interior, 0.5 * (right - left) /
                                np.maximum(curvature, 1e-15), 0), -0.5, 0.5)

    df = offset(power[rows, gi, np.maximum(fi-1, 0)],
                power[rows, gi, np.minimum(fi+1, len(FREQ)-1)], (fi > 0) & (fi < len(FREQ)-1))
    dg = offset(power[rows, np.maximum(gi-1, 0), fi],
                power[rows, np.minimum(gi+1, len(G)-1), fi], (gi > 0) & (gi < len(G)-1))
    return np.stack((FREQ[fi] + df / 2, G[gi] + 2 * dg), axis=1)


def oscillator(p):
    return np.exp(2j * np.pi * (p[..., :1] * T + 0.5 * p[..., 1:] * T**2))


def encode(signals):
    features, anchors = [], []
    for start in range(0, len(signals), 32):
        x = signals[start:start+32].astype(np.complex64)
        power = np.mean(abs(x)**2, axis=1)
        first = coarse_peak(x)
        atom = oscillator(first)
        residual = x - np.mean(x * atom.conj(), axis=1, keepdims=True) * atom
        second = coarse_peak(residual.astype(np.complex64))
        pair = np.stack((first, second), axis=1)
        demod = x[:, None] * oscillator(pair).conj()
        coherent = demod.mean(axis=-1, keepdims=True)
        aligned = demod * np.exp(-1j * np.angle(coherent)) / np.sqrt(power[:, None, None])
        geometry = (pair / [28, 56]).reshape(len(x), 4)
        features.append(np.column_stack((aligned.real.reshape(len(x), -1),
                                         aligned.imag.reshape(len(x), -1),
                                         np.log(power), abs(coherent[:, :, 0]), geometry)))
        anchors.append(pair)
    return tuple(torch.from_numpy(np.concatenate(items).astype(np.float32)) for items in (features, anchors))


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(519, 256), nn.LayerNorm(256), nn.SiLU(),
                                     nn.Linear(256, 192), nn.LayerNorm(192), nn.SiLU(),
                                     nn.Linear(192, 128), nn.SiLU())
        self.readout = nn.Linear(128, 9)
        nn.init.normal_(self.readout.weight, std=0.002)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer("scale", torch.tensor([1., 4.]))

    def forward(self, x, anchor):
        y = self.readout(self.encoder(x))
        delta = 4 * self.scale * torch.tanh(y[:, :8].reshape(-1, 2, 2, 2))
        close = anchor[:, :1] + delta[:, 0]
        wide = anchor + delta[:, 1]
        return close, wide, y[:, 8]


def pair_loss(pred, truth, scale):
    error = (pred - truth) / scale
    flipped = (pred - truth.flip([1])) / scale
    def penalty(e):
        return F.smooth_l1_loss(e, torch.zeros_like(e), beta=.25, reduction="none").mean((1, 2))
    return torch.minimum(penalty(error), penalty(flipped))


def train(net, features, anchors, target, fit):
    optimizer = torch.optim.AdamW(net.parameters(), lr=fit["lr"], weight_decay=fit["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, fit["epochs"], eta_min=fit["final_lr"])
    is_close = ((target[:, 1] - target[:, 0]).abs() / net.scale).amax(1) <= 4
    history = []
    for epoch in range(fit["epochs"]):
        total = 0.
        for ids in torch.randperm(len(features)).split(fit["batch"]):
            near, far, logit = net(features[ids], anchors[ids])
            target_close = is_close[ids]
            regression = torch.where(target_close, pair_loss(near, target[ids], net.scale),
                                      pair_loss(far, target[ids], net.scale))
            loss = regression.mean() + F.binary_cross_entropy_with_logits(logit, target_close.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(ids)
        scheduler.step()
        history.append(total / len(target))
        if (epoch + 1) % 8 == 0:
            print("epoch", epoch + 1, "train loss", history[-1], flush=True)
    return history


def gate_reference():
    ids, predictions = [], []
    for path, name in (("drop_gap2_ls_v1/low.npz", "LS/parameters"),
                       ("ls_shortlist_v1/outputs.npz", "full_final")):
        with np.load(AREA / path) as z:
            ids.append(z["original_train_ids"])
            predictions.append(z[name])
    return np.concatenate(ids), np.concatenate(predictions)


def events(pred, truth, tol):
    return np.column_stack((score.strict_match(pred, truth, tol)["success"],
                            score.ordinary_match(pred, truth)["counts"][:, 0]))


def evaluate(out, name, net, dataset, ids, ls):
    features, anchors = encode(dataset["signals"][ids])
    with torch.inference_mode():
        close, wide, logit = net(features, anchors)
        pred = torch.where(logit[:, None, None] >= 0, close, wide).numpy()
    truth, tol = dataset["truth"][ids], dataset["tolerance"][ids]
    group, snr = dataset["group"][ids], dataset["snr"][ids]
    main, control, ref = (events(p, truth, tol) for p in (pred, anchors.numpy(), ls))
    np.savez_compressed(out / (name + ".npz"), ids=ids, predictions=pred, ls=ls, anchors=anchors.numpy(),
                        close_logit=logit.numpy(), events=main, ls_events=ref, coarse_events=control)
    cells = {}
    for pop, snr_mask in (("all", np.ones(len(ids), bool)), ("low", snr < 0), ("high", snr >= 10)):
        for label, mask in [("overall", snr_mask)] + [
                (group_name, snr_mask & (group == g)) for g, group_name in enumerate(data.GROUP_NAMES)]:
            count = main[mask].sum(0)
            base = ref[mask].sum(0)
            cells[pop + "/" + label] = dict(n=int(mask.sum()), learned=count.tolist(), LS=base.tolist(),
                coarse=control[mask].sum(0).tolist(), union_ls_oracle=np.maximum(main, ref)[mask].sum(0).tolist(),
                passed=bool((count >= base).all()))
    rng = np.random.default_rng(2612113)
    draws = rng.integers(len(ids), size=(2000, len(ids)))
    delta_pp = (main-ref) * [100, 50]
    return dict(cells=cells, gate_passes=sum(v["passed"] for k,v in cells.items() if not k.startswith("all/")),
                delta_pp=delta_pp.mean(0).tolist(),
                descriptive_paired_ci_pp=np.percentile(delta_pp[draws].mean(1), [2.5,97.5], axis=0).T.tolist())


def run(out, device):
    cfg = json.loads(PROTOCOL.read_text())
    torch.manual_seed(cfg["fit"]["seed"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = AREA / "data/train.npz"
    if data.digest(source) != cfg["original_train_sha256"]:
        raise ValueError("original TRAIN identity changed")
    gate, ls = gate_reference()
    ids = np.setdiff1d(np.arange(4096), gate)
    if len(gate) != 512 or len(ids) != 3584 or len(np.unique(gate)) != 512 or not np.isin(gate, np.arange(4096)).all():
        raise ValueError("gate ID contract changed")
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(protocol_sha256=data.digest(PROTOCOL), source_sha256=data.digest(Path(__file__)),
                    generator_sha256=data.digest(Path(data.__file__)), scorer_sha256=data.digest(Path(score.__file__)),
                    train_sha256=data.digest(source), torch=torch.__version__, numpy=np.__version__,
                    device=device, cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                    accelerator=torch.cuda.get_device_name(0) if device == "cuda" else None)
    with np.load(source) as z:
        seen = set(z["record_c64_sha256"].tolist())
        seen_truth = set(z["truth_sha256"].tolist())
        features, anchors = encode(z["signals"][ids])
        batches = [(features, anchors, torch.tensor(z["truth"][ids], dtype=torch.float32))]
    synthetic = cfg["synthetic_train"]
    for block in range(synthetic["blocks"]):
        a, _ = data.generate(synthetic["size"], synthetic["first_seed"] + block)
        for field, hashes in (("record_c64_sha256", seen), ("truth_sha256", seen_truth)):
            new = set(a[field].tolist())
            if not hashes.isdisjoint(new):
                raise ValueError("overlapping synthetic TRAIN " + field)
            hashes.update(new)
        batches.append((*encode(a["signals"]), torch.tensor(a["truth"], dtype=torch.float32)))
    net = PairNet().to(device)
    x, p, y = (torch.cat(items).to(device) for items in zip(*batches))
    print("training", len(x), "records", flush=True)
    history = train(net, x, p, y, cfg["fit"])
    torch.save(net.state_dict(), out / "final.pt")
    manifest.update(checkpoint_sha256=data.digest(out / "final.pt"), train_loss=history,
                    train_count=len(y), parameters=sum(t.numel() for t in net.parameters()))
    (out / "training.json").write_text(json.dumps(manifest, indent=2))
    np.save(out / "original_fit_ids.npy", ids)
    frozen = PairNet().eval()
    frozen.load_state_dict(torch.load(out / "final.pt", weights_only=True, map_location="cpu"))
    with np.load(source) as z:
        result = {"gate": evaluate(out, "gate", frozen, z, gate, ls)}
    if result["gate"]["gate_passes"] == 10:
        with np.load(AREA / "qr_entry_development_v1/score/records.npz") as z, np.load(AREA / "data/validation.npz") as v:
            val_ids = z["record_index"]
            if not np.array_equal(val_ids, np.arange(512)) or not np.array_equal(z["truth"], v["truth"]):
                raise ValueError("validation order changed")
            result["validation"] = evaluate(out, "validation", frozen, v, val_ids, z["fullLS/parameters"])
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result["gate"]["cells"]["all/overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=AREA / "demod_set_v1")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(args.out, args.device)
