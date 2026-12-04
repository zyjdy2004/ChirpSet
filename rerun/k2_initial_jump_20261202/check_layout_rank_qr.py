"""Compare the frozen detector with a layout-preserving QR fast path."""

import json
import os
from pathlib import Path

import torch

from rerun.k2_initial_jump_20261202 import check_full_rank_qr as control


run = control.run


class LayoutRankQR(control.CachedDetectionLS):
    """Use the original gathered tensor layout in the full-rank solve."""

    def _linear_state(self, x, p):
        atoms = self.atoms(p)
        q, r = torch.linalg.qr(atoms, mode="reduced")
        diagonal = r.diagonal(dim1=-2, dim2=-1).abs()
        safe = diagonal.amin(1) > 1e-5 * diagonal.amax(1)
        if bool(safe.all()):
            # Match the strides and conjugate view produced by the row gather.
            triangular = r.transpose(-2, -1).contiguous().transpose(-2, -1)
            rhs = q.transpose(-2, -1).contiguous().conj()
            inverse = torch.linalg.solve_triangular(triangular, rhs, upper=True).contiguous()
        else:
            inverse = torch.empty((len(x), p.shape[1], x.shape[1]), device=x.device, dtype=x.dtype)
            if bool(safe.any()):
                inverse[safe] = torch.linalg.solve_triangular(r[safe], q[safe].mH, upper=True)
            inverse[~safe] = torch.linalg.pinv(atoms[~safe], rtol=1e-10)
        amplitude = (inverse @ x[..., None])[..., 0]
        residual = x - (atoms @ amplitude[..., None])[..., 0]
        return atoms, inverse, amplitude, residual


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = run.joint.base.AREA
    folder = root / run.RUN_NAME
    out = folder / "layout_rank_qr_check.json"
    if out.exists():
        raise FileExistsError(out)
    parent = json.loads((folder / "summary.json").read_text())
    env, old, _, sources = run.setup(root)
    weight = folder / "head.pt"
    assert parent["training"]["sources"] == sources
    assert parent["training"]["head_sha256"] == run.joint.data.digest(weight)
    assert type(env[1]) is control.CachedDetectionLS
    fast = [env[0], LayoutRankQR(device=env[1].device), *env[2:]]
    norm = torch.load(weight, map_location="cuda", weights_only=True)
    head = run.Head(parent["training"]["width"]).cuda().eval()
    head.load_state_dict(norm["state"])
    timing = control.measure((env, fast), old, head, norm, parent)
    quality = control.replay(fast, old, head, norm, parent, folder)
    run.detection.dump(out, dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"], quality=quality, timing=timing,
                                parent_sha256=run.joint.data.digest(folder / "summary.json"),
                                control_sha256=run.joint.data.digest(Path(control.__file__)),
                                source_sha256=run.joint.data.digest(Path(__file__))))


if __name__ == "__main__":
    main()
