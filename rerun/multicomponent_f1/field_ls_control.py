"""Conventional LS with the same full-field candidate support as the network.

No learned scores or true count enter this control. At each step select the
unused field candidate most correlated with the current residual, then use the
unchanged 30-step joint LS fit and the existing 11-start two-target refinement.
Validation penalty selection is development only, not calibrated confirmation.
"""
from pathlib import Path
import argparse
import json
import os
import time
import numpy as np
import torch
from pilot import dump, digest
from ls_detection import DetectionLS, PENALTIES, select_order
from audit_set_results import count, summary


@torch.no_grad()
def paths(x, candidates, solver):
    batch, maximum = len(x), 10
    positions = np.full((batch, maximum, maximum, 2), np.nan)
    rss = np.empty((batch, maximum+1)); rss[:, 0] = x.abs().square().sum(-1).cpu().numpy()
    A = solver.atoms(candidates)
    used = torch.zeros(candidates.shape[:2], dtype=torch.bool, device=x.device)
    index = torch.arange(batch, device=x.device)
    residual, p = x, None
    selected = []
    for k in range(1, maximum+1):
        score = (A.conj()*residual[..., None]).sum(1).abs().square().masked_fill(used, -torch.inf)
        choice = score.argmax(-1); used[index, choice] = True; selected.append(choice.cpu().numpy())
        candidate = candidates[index, choice]
        p = candidate[:, None] if p is None else torch.cat((p, candidate[:, None]), 1)
        p, _, residual, _ = solver.fit(x, p, iterations=30)
        if k == 2:
            p, _, residual, _, _ = solver.refine_pair_multistart(x, p)
        positions[:, k-1, :k] = p.cpu().numpy()
        rss[:, k] = residual.abs().square().sum(-1).cpu().numpy()
        assert np.isfinite(rss[:, k]).all()
        assert (rss[:, k] <= rss[:, k-1]+1e-8*np.maximum(rss[:, 0], 1)).all()
    return positions, rss, np.stack(selected, -1)


def evaluate(data, fit):
    all_rows = np.array([[count(fit['paths'][i, k-1, :k] if k else np.empty((0, 2)), gt[:n])
        for k in range(11)] for i, (gt, n) in enumerate(zip(data['truth'], data['k']))])
    index = np.arange(len(data['k']))
    h0 = data['k'] == 0
    reports = []
    for penalty in PENALTIES:
        order = select_order(fit['rss'][:, :11], penalty)
        rows = all_rows[index, order]
        reports.append(dict(penalty=float(penalty), signal=summary(rows[~h0]), all=summary(rows),
            middle=summary(rows[(data['k'] > 0)&(data['snr'] >= -5)&(data['snr'] <= 5)]),
            h0_nonempty=int((order[h0] > 0).sum()), selected_order_mean=float(order.mean())))
    eligible = [r for r in reports if r['h0_nonempty'] <= 2]
    best = max(eligible, key=lambda r: (r['signal']['f1'], -r['h0_nonempty'], r['penalty']))
    return dict(validation_best_h0_at_most_two=best, bic=next(r for r in reports if r['penalty'] == 1.), curves=reports)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--field', type=Path, required=True)
    ap.add_argument('--original', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out/'paths.npz').exists()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False
    data = np.load(a.field/'validation_queries.npz')
    old_data = np.load(a.original/'validation_queries.npz')
    for name in ('signals', 'truth', 'k', 'snr'):
        np.testing.assert_array_equal(data[name], old_data[name])
    solver = DetectionLS(); results, errors, choices = [], [], []
    started = time.monotonic()
    for first in range(0, len(data['k']), 32):
        x = torch.as_tensor(data['signals'][first:first+32], device='cuda', dtype=torch.complex128)
        candidates = torch.as_tensor(data['initial'][first:first+32], device='cuda', dtype=torch.float64)
        pp, rr, cc = paths(x, candidates, solver)
        results.append(pp); errors.append(rr); choices.append(cc)
        print('FIELD_LS', first+len(x), time.monotonic()-started, flush=True)
    fit = dict(paths=np.concatenate(results), rss=np.concatenate(errors), selected_candidate=np.concatenate(choices))
    np.savez_compressed(a.out/'paths.npz', **fit)
    original = np.load(a.original/'validation_ls.npz')
    report = dict(status='complete', field_ls=evaluate(data, fit), original_ls10=evaluate(data, original),
        seconds=time.monotonic()-started, sources={n: digest(Path(__file__).with_name(n)) for n in ('field_ls_control.py', 'audit_set_results.py')},
        solver_sha256=digest(Path(__file__).resolve().parents[1]/'gidlund_20261124/chirp_ls.py'),
        paths_sha256=digest(a.out/'paths.npz'), original_paths_sha256=digest(a.original/'validation_ls.npz'),
        data_sha256=digest(a.field/'validation_queries.npz'),
        scope='Same-observation development control. Penalties selected on validation with at most 2/42 H0 nonempty records, not an independent PFA guarantee.',
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'comparison.json', report)
    print(json.dumps({name: {key: value for key, value in report[name].items() if key != 'curves'}
        for name in ('field_ls', 'original_ls10')}, indent=2))


if __name__ == '__main__':
    main()
