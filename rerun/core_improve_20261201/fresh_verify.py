"""Fresh-observation verification of the adopted 32,422-parameter model.

Structure is frozen: it was selected on the reused development/regression cells
only. The arm's own strict 4096-H0 cutoff is fitted on the fresh calibration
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

from rerun.core_improve_20261201 import model as attempt  # noqa: E402
from rerun.core_combo_deletions_20261201 import fresh_verify as base  # noqa: E402
from rerun.core_module_deletions_20261201 import score as scorer  # noqa: E402
from rerun.core_module_deletions_20261201 import train as frozen_train  # noqa: E402

STUDY = ROOT/'results/core_improve_20261201'
ARM = 'heads_realloc'


def load_model():
    state = torch.load(STUDY/ARM/'selected_state.pth', map_location='cpu', weights_only=False)
    net = attempt.build()
    net.load_state_dict(state['model'], strict=True)
    net = net.to('cuda').eval()
    net.stages = 1
    return net, json.loads((STUDY/ARM/'done.json').read_text(encoding='utf-8'))


def main():
    frozen_train.old.configure_cuda()
    net, done = load_model()
    groups = {tag: base.load(tag) for tag in ('calibration_noise', 'test_noise', 'mixed')}
    network = {}
    for tag, data in groups.items():
        network[tag] = base.forward(net, data['signals'])
        print('FRESH_FORWARD', tag, len(data['signals']), flush=True)
    cut = scorer.cutoff(scorer.decide(network['calibration_noise']['mu'])[1])
    ls_cut = scorer.cutoff(scorer.ls_choices(groups['calibration_noise']['ls_rss'])[1])
    report = dict(variant='heads_realloc', parameters=done['parameters'], proposals=10,
                  stages=1, observations='f1_core_confirmation_20261201 fresh data',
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
                           paired=base.paired(mine, theirs))
    print('FRESH32_MIXED', json.dumps(report['mixed'], indent=2), flush=True)
    print('FRESH32_PFA', json.dumps(report['test_pfa'], indent=2), flush=True)
    (STUDY/'fresh_verify.json').write_text(json.dumps(report, indent=2, default=float),
                                           encoding='utf-8')
    np.savez_compressed(STUDY/'fresh_counts.npz', network=mine, ls=theirs)


if __name__ == '__main__':
    main()
