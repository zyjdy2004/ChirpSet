"""Close-pair success of the final model against iterative LS on the same records."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rerun.core_module_deletions_20261201 import score as sc  # noqa: E402

DATA = ROOT/'results/paper_rerun_20261201/pair'
REFERENCE = ROOT/'results/ojsp_selected_20261126/detection'
SCORE = ROOT/'results/core_improve_20261201/heads_realloc_score.json'


def success(estimates, truth, gap, axis):
    count = len(estimates)
    if count < 2:
        return False
    tol = np.array([min(.5, gap/3) if axis == 'f' else .5,
                    min(2., gap/3) if axis == 'g' else 2.])
    for i in range(count):
        for j in range(i+1, count):
            cost = np.max(np.abs(estimates[[i, j]][:, None, :]-truth[None, :, :])/tol,
                          axis=-1)
            rows, columns = linear_sum_assignment(cost)
            if cost[rows, columns].max() < 1:
                return True
    return False


def final_sets(parameters, choices):
    out = []
    for row, count in enumerate(choices):
        out.append(parameters[row, count-1, :count] if count else np.zeros((0, 2)))
    return out


def main():
    cut = float(json.loads(SCORE.read_text(encoding='utf-8'))['cutoff'])
    with np.load(REFERENCE/'calibration_noise.npz', allow_pickle=False) as z:
        ls_cut = float(sc.cutoff(sc.ls_choices(z['ls_rss'])[1])['cutoff'])
    rows = []
    for path in sorted(DATA.glob('*.npz')):
        with np.load(path, allow_pickle=False) as z:
            data = {name: z[name] for name in z.files}
        axis = path.stem.split('_')[0]
        gap = float(path.stem.split('_')[1])
        truth = data['truth'][:, :2]
        choices, _ = sc.decide(data['final|mu'], cutoff=cut)
        mine = final_sets(data['final|parameters'], choices)
        ls_choices, _ = sc.ls_choices(data['ls_rss'], threshold=ls_cut)
        theirs = final_sets(data['ls_path'], ls_choices)
        ours = sum(success(mine[r], truth[r], gap, axis) for r in range(len(truth)))
        ls = sum(success(theirs[r], truth[r], gap, axis) for r in range(len(truth)))
        rows.append(dict(file=path.stem, axis=axis, gap=gap, n=len(truth),
                         ours=ours, ls=ls))
    total_o = sum(r['ours'] for r in rows)
    total_l = sum(r['ls'] for r in rows)
    total_n = sum(r['n'] for r in rows)
    wins = sum(1 for r in rows if r['ours'] > r['ls'])
    ties = sum(1 for r in rows if r['ours'] == r['ls'])
    report = dict(ours=total_o, ls=total_l, n=total_n, wins=wins, ties=ties,
                  settings=len(rows), rows=rows)
    (ROOT/'results/paper_rerun_20261201/pair_vs_ls.json').write_text(
        json.dumps(report, indent=2, default=float), encoding='utf-8')
    print('PAIR_VS_LS', json.dumps(dict(ours=total_o, ls=total_l, n=total_n,
                                        wins=wins, ties=ties,
                                        settings=len(rows))), flush=True)
    for r in rows[:6]:
        print(f"  {r['file']:14s} ours={r['ours']:3d} ls={r['ls']:3d}")


if __name__ == '__main__':
    main()
