"""Fresh-observation verification of the frozen compact arm against Iterative LS.

The observations come from the completed confirmation study, generated
independently of every structural choice made here: this arm was selected on the
reused development/regression cells only. No threshold tuning happens on these
records. The arm's own strict 4096-H0 cutoff is fitted on the fresh calibration
split and then frozen before the mixed labels are scored.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rerun.core_combo_deletions_20261201 import model as combo  # noqa: E402
from rerun.core_module_deletions_20261201 import score as scorer  # noqa: E402
from rerun.core_module_deletions_20261201 import train as frozen_train  # noqa: E402
from rerun.core_query_deletion_20261201.queries import observation_queries  # noqa: E402
from rerun.f1_core_stages_20261130 import evaluate as stages  # noqa: E402

STUDY = ROOT/'results/core_combo_deletions_20261201'
DATA = ROOT/'results/f1_core_confirmation_20261201/results'
VARIANT = 'no_base_context_value_out_wave'
FIELDS = ('parameters', 'quality', 'cardinality', 'mu', 'expected')
BATCH = 16
DRAWS = 2000
SEED = 746903


def load_model(device='cuda'):
    done = json.loads((STUDY/VARIANT/'done.json').read_text(encoding='utf-8'))
    state = torch.load(STUDY/VARIANT/'selected_state.pth', map_location='cpu',
                       weights_only=False)
    net = combo.ComboDeletionCore(set(done['modules']))
    net.load_state_dict(state['model'], strict=True)
    net = net.to(device).eval()
    net.stages = 1
    return net, done


@torch.no_grad()
def forward(net, signals):
    parts = []
    for start in range(0, len(signals), BATCH):
        x = torch.as_tensor(signals[start:start+BATCH], device='cuda',
                            dtype=torch.complex64)
        output = net(x, *observation_queries(x, 10))
        parts.append(stages.stage_arrays(output, 1))
    return {name: np.concatenate([part[name] for part in parts]) for name in FIELDS}


def load(tag):
    with np.load(DATA/(tag+'.npz'), allow_pickle=False) as z:
        return dict(signals=z['signals'], truth=z['truth'], k=z['k'],
                    ls_rss=z['ls_rss'], ls_path=z['ls_path'])


def paired(a, b, draws=DRAWS, seed=SEED):
    """Record-level paired bootstrap of the pooled F1 difference a - b."""
    generator = np.random.Generator(np.random.PCG64(seed))
    n = len(a)
    point = scorer.f1(a.sum(0)) - scorer.f1(b.sum(0))
    values = [scorer.f1(a[i].sum(0)) - scorer.f1(b[i].sum(0))
              for i in (generator.integers(0, n, n) for _ in range(draws))]
    values = np.asarray(values)
    return dict(difference=float(point),
                ci95=[float(np.quantile(values, .025)), float(np.quantile(values, .975))],
                draws=draws, seed=seed, unit='record', paired=True)


def main():
    frozen_train.old.configure_cuda()
    net, done = load_model()
    groups = {tag: load(tag) for tag in ('calibration_noise', 'test_noise', 'mixed')}
    network = {}
    for tag, data in groups.items():
        network[tag] = forward(net, data['signals'])
        print('FRESH_FORWARD', tag, len(data['signals']), flush=True)
    # Cutoffs are fitted on the fresh calibration H0 only.
    cut = scorer.cutoff(scorer.decide(network['calibration_noise']['mu'])[1])
    ls_cut = scorer.cutoff(scorer.ls_choices(groups['calibration_noise']['ls_rss'])[1])
    report = dict(variant=VARIANT, parameters=done['parameters'], proposals=10, stages=1,
                  observations='f1_core_confirmation_20261201 fresh data',
                  cutoff=cut, ls_cutoff=ls_cut)
    noise = groups['test_noise']
    choices, _ = scorer.decide(network['test_noise']['mu'], cutoff=cut['cutoff'])
    ls_choices, _ = scorer.ls_choices(noise['ls_rss'], threshold=ls_cut['cutoff'])
    report['test_pfa'] = dict(
        network=dict(nonempty=int((choices > 0).sum()), n=len(choices),
                     wilson95=scorer.wilson(int((choices > 0).sum()), len(choices))),
        ls=dict(nonempty=int((ls_choices > 0).sum()), n=len(ls_choices),
                wilson95=scorer.wilson(int((ls_choices > 0).sum()), len(ls_choices))))
    mixed = groups['mixed']
    choices, _ = scorer.decide(network['mixed']['mu'], cutoff=cut['cutoff'])
    ls_choices, _ = scorer.ls_choices(mixed['ls_rss'], threshold=ls_cut['cutoff'])
    mine = scorer.count_rows(network['mixed']['parameters'], choices, mixed['truth'], mixed['k'])
    theirs = scorer.count_rows(mixed['ls_path'], ls_choices, mixed['truth'], mixed['k'])
    report['mixed'] = dict(network=scorer.summarize(mine), ls=scorer.summarize(theirs),
                           paired=paired(mine, theirs))
    print('FRESH_MIXED', json.dumps(report['mixed'], indent=2), flush=True)
    print('FRESH_PFA', json.dumps(report['test_pfa'], indent=2), flush=True)
    (STUDY/'fresh_verify.json').write_text(json.dumps(report, indent=2, default=float),
                                           encoding='utf-8')
    np.savez_compressed(STUDY/'fresh_counts.npz', network=mine, ls=theirs)


if __name__ == '__main__':
    main()
