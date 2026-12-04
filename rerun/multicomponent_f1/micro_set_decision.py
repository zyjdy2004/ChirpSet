"""Posterior ratio-of-expectations F1 decision; validation predictions only.

This is a secondary readout of one frozen network, not another training run.
It is explicitly a probability cutoff derived from the stated objective, not
a threshold-free detector, finite-sample expected-ratio optimum, or CFAR rule.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from audit_set_results import count, summary


def project(q):
    k = np.arange(q.shape[-1])
    return q*np.minimum(1, k[None, None, :]/np.maximum(q.sum(1, keepdims=True), 1e-12))


def optimal_cutoff(probabilities, expected_truth):
    values = np.sort(np.asarray(probabilities, float).ravel())[::-1]
    score = 2*values.cumsum()/(np.arange(1, len(values)+1)+expected_truth)
    if not len(values) or score.max() <= 0:
        return 1., 0.
    best = float(score.max())
    # Dinkelbach stationarity: include a candidate when 2*p > optimal ratio.
    return best/2, best


def verify():
    p = np.array([.9, .45, .1, .05])
    expected_truth = 1.8
    threshold, objective = optimal_cutoff(p, expected_truth)
    brute = max(2*np.dot(np.array(m), p)/(sum(m)+expected_truth)
                for m in itertools.product([0, 1], repeat=4))
    action = p > threshold
    achieved = 2*p[action].sum()/(action.sum()+expected_truth)
    np.testing.assert_allclose([objective, achieved], brute, atol=1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--validation-data', type=Path, required=True)
    a = ap.parse_args()
    verify()
    val = np.load(a.out/'validation_conditional_predictions.npz')
    validation_data = np.load(a.validation_data)
    conditional = project(val['quality'])
    score = (conditional*val['cardinality'][:, None, :]).sum(-1)
    expected_truth = float((val['cardinality']*np.arange(val['cardinality'].shape[1])).sum())
    threshold, objective = optimal_cutoff(score[validation_data['valid']], expected_truth)
    # The selection above never reads validation truth or true count.
    report = dict(status='complete', cutoff=threshold, validation_posterior_objective=objective,
        validation_expected_truth=expected_truth, selection_uses_true_labels=False,
        scope='Secondary posterior micro-F1 ratio readout, no PFA guarantee; fixed-query association approximation',
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__), a.out/'validation_conditional_predictions.npz']})
    for split, input_file in (('validation', a.validation_data), ('test', a.out/'test_queries.npz')):
        data = np.load(input_file)
        pred = np.load(a.out/(split+'_conditional_predictions.npz'))
        q = project(pred['quality'])
        confidence = (q*pred['cardinality'][:, None, :]).sum(-1)
        selected = (confidence > threshold) & data['valid']
        rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
                         zip(pred['parameters'], selected, data['truth'], data['k'])])
        groups = {str(g): data['groups'] == g for g in np.unique(data['groups'])}
        groups.update(signal_present=data['k'] > 0, noise=data['k'] == 0)
        report[split] = {}
        for group, mask in groups.items():
            if not mask.any():
                continue
            report[split][group] = summary(rows[mask])
            if group == 'noise':
                report[split][group].update(p_nonempty=float((rows[mask, 1] > 0).mean()),
                                           fp_per_record=float(rows[mask, 1].mean()))
        np.savez_compressed(a.out/(split+'_micro_predictions.npz'), selected=selected, counts=rows,
                            confidence=confidence, cutoff=threshold)
    (a.out/'micro_decision.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({g: report['test'][g] for g in ('signal_present', 'mixed', 'noise')}, indent=2))


if __name__ == '__main__':
    main()
