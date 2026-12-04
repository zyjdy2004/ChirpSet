"""Independent statistics from saved predictions, without inference or fitting.

The published matching convention is reproduced explicitly. Ground-truth count
LS and all-query coverage are clearly separated as diagnostics, not estimators.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count(pred, truth):
    if not len(pred) or not len(truth):
        return np.array([0, len(pred), len(truth), 0, 0], float)
    d = np.linalg.norm((pred[:, None] - truth[None]) / [64., 256.], axis=-1)
    i, j = linear_sum_assignment(d)
    ok = d[i, j] < .05
    squared = (pred[i[ok]] - truth[j[ok]]) ** 2
    return np.r_[ok.sum(), len(pred)-ok.sum(), len(truth)-ok.sum(), squared.sum(0)]


def summary(rows):
    tp, fp, fn, sf, sg = np.asarray(rows).sum(0)
    n = len(rows)
    predicted = rows[:, 0] + rows[:, 1]
    truth = rows[:, 0] + rows[:, 2]
    return dict(n=n, tp=int(tp), fp=int(fp), fn=int(fn),
                precision=float(tp/max(tp+fp, 1)), recall=float(tp/max(tp+fn, 1)),
                f1=float(2*tp/max(2*tp+fp+fn, 1)),
                count_mae=float(abs(predicted-truth).mean()),
                exact_count_rate=float((predicted == truth).mean()),
                complete_set_rate=float(((rows[:, 1] == 0) & (rows[:, 2] == 0)).mean()),
                matched_mse_f=float(sf/tp) if tp else None,
                matched_mse_gamma=float(sg/tp) if tp else None)


def interval(success, total):
    return [float(beta.ppf(.025, success, total-success+1)) if success else 0.,
            float(beta.ppf(.975, success+1, total-success)) if success < total else 1.]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    data = dict(np.load(out/'test_queries.npz'))
    saved = dict(np.load(out/'test_predictions.npz'))
    source_summary = json.loads((out/'summary.json').read_text())
    n = len(data['k'])
    assert n == 1088 and int((data['k'] > 0).sum()) == 832
    assert all(np.isfinite(data[key]).all() for key in ('signals', 'truth', 'initial'))
    assert source_summary['test_sha256'] == sha(out/'test_queries.npz')
    all_counts = {name: value for name, value in saved.items() if '|' not in name}
    for name in ('fixed', 'continuous'):
        parameters, selected = saved[name+'|parameters'], saved[name+'|selected']
        assert np.isfinite(parameters).all()
        assert not (selected & ~data['valid']).any()
        rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
                         zip(parameters, selected, data['truth'], data['k'])])
        np.testing.assert_allclose(rows, all_counts[name], atol=1e-8)
    fit = dict(np.load(out/'test_ls.npz'))
    selection = source_summary['ls_selection']
    for name, maximum, penalty in (
        ('LS_BIC', 20, 1.), ('LS_validated', 20, selection['20']['selection']['penalty']),
        ('LS_count_prior', 10, selection['10']['selection']['penalty'])
    ):
        rss = fit['rss'][:, :maximum+1]
        cost = 256*np.log(np.maximum(rss/rss[:, :1], 1e-300))
        cost += 4*np.arange(maximum+1)*np.log(256)*penalty
        order = cost.argmin(1)
        pred = [fit['paths'][i, k-1, :k] if k else np.empty((0, 2)) for i, k in enumerate(order)]
        rows = np.array([count(p, gt[:k]) for p, gt, k in zip(pred, data['truth'], data['k'])])
        np.testing.assert_allclose(rows, all_counts[name], atol=1e-8)
    spatial_path = out/'test_spatial_predictions.npz'
    if spatial_path.exists():
        spatial = dict(np.load(spatial_path))
        rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
                         zip(spatial['parameters'], spatial['selected'], data['truth'], data['k'])])
        np.testing.assert_allclose(rows, spatial['counts'], atol=1e-8)
        all_counts['spatial'] = rows
    conditional_path = out/'test_conditional_predictions.npz'
    if conditional_path.exists():
        conditional = dict(np.load(conditional_path))
        rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
                         zip(conditional['parameters'], conditional['selected'], data['truth'], data['k'])])
        np.testing.assert_allclose(rows, conditional['counts'], atol=1e-8)
        np.testing.assert_allclose(conditional['cardinality'].sum(1), 1, atol=1e-6)
        assert np.isfinite(conditional['quality']).all()
        assert not (conditional['selected'] & ~data['valid']).any()
        all_counts['conditional'] = rows
        micro_path = out/'test_micro_predictions.npz'
        if micro_path.exists():
            micro = dict(np.load(micro_path))
            rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
                             zip(conditional['parameters'], micro['selected'], data['truth'], data['k'])])
            np.testing.assert_allclose(rows, micro['counts'], atol=1e-8)
            all_counts['conditional_micro'] = rows
    learned = [name for name in ('fixed', 'continuous', 'spatial', 'conditional', 'conditional_micro') if name in all_counts]
    for name, rows in all_counts.items():
        np.testing.assert_equal(rows[:, 0]+rows[:, 2], data['k'])
        assert np.isfinite(rows).all()
    groups = {}
    indices = {'signal_present': np.flatnonzero(data['k'] > 0),
               **{str(g): np.flatnonzero(data['groups'] == g) for g in np.unique(data['groups'])}}
    for group, ix in indices.items():
        groups[group] = {name: summary(rows[ix]) for name, rows in all_counts.items()}
        if group == 'noise':
            for name, rows in all_counts.items():
                success = int((rows[ix, 1] > 0).sum())
                groups[group][name].update(p_nonempty=success/len(ix),
                    p_nonempty_ci95=interval(success, len(ix)), fp_per_record=float(rows[ix, 1].mean()))
    rng = np.random.default_rng(741311)
    comparison = {}
    prior_comparison = {}
    for group in ('signal_present', 'mixed'):
        ix = indices[group]
        strata = [ix[data['groups'][ix] == g] for g in np.unique(data['groups'][ix])]
        samples = np.concatenate([rng.choice(ids, (4000, len(ids))) for ids in strata], axis=1)
        def bootstrap_f1(rows):
            sums = rows[samples, :3].sum(1)
            return 2*sums[:, 0]/np.maximum(2*sums[:, 0]+sums[:, 1]+sums[:, 2], 1)
        reference = bootstrap_f1(all_counts['LS_validated'])
        prior_reference = bootstrap_f1(all_counts['LS_count_prior'])
        comparison[group] = {}
        prior_comparison[group] = {}
        for name in learned:
            if name in all_counts:
                difference = bootstrap_f1(all_counts[name])-reference
                comparison[group][name] = dict(
                    f1_difference=groups[group][name]['f1']-groups[group]['LS_validated']['f1'],
                    paired_stratified_ci95=np.quantile(difference, [.025, .975]).tolist())
                prior_difference = bootstrap_f1(all_counts[name])-prior_reference
                prior_comparison[group][name] = dict(
                    f1_difference=groups[group][name]['f1']-groups[group]['LS_count_prior']['f1'],
                    paired_stratified_ci95=np.quantile(prior_difference, [.025, .975]).tolist())
    diagnostic = {}
    active_truth = data['truth'][np.arange(data['truth'].shape[1])[None, :] < data['k'][:, None]]
    outside = ((abs(data['truth'][:, :, 1]) > 64) &
               (np.arange(data['truth'].shape[1])[None, :] < data['k'][:, None])).any(1)
    diagnostic['truth_support'] = dict(minimum=active_truth.min(0).tolist(), maximum=active_truth.max(0).tolist(),
        records_outside_ls_gamma_support=np.flatnonzero(outside).tolist(),
        counts_for_those_records={name: rows[outside, :3].tolist() for name, rows in all_counts.items()})
    oracle = np.array([count(fit['paths'][i, k-1, :k] if k else np.empty((0, 2)), gt[:k])
                       for i, (gt, k) in enumerate(zip(data['truth'], data['k']))])
    diagnostic['truth_count_LS_not_a_detector'] = summary(oracle[data['k'] > 0])
    for name in ('fixed', 'continuous'):
        r = saved[name+'|probabilities'][data['k'] == 0]
        pzero = np.prod(1-r, axis=1)
        diagnostic[name+'_noise_posterior'] = dict(
            mean_expected_count=float(r.sum(1).mean()),
            mean_p_empty=float(pzero.mean()), max_p_empty=float(pzero.max()))
    victories = {}
    cells = [g for g in groups if g.startswith('snr')]
    for name in learned:
        if name in all_counts:
            differences = [groups[g][name]['f1']-groups[g]['LS_validated']['f1'] for g in cells]
            victories[name] = dict(n_cells=len(cells), wins=int(np.sum(np.array(differences) > 1e-12)),
                                   ties=int(np.sum(abs(np.array(differences)) <= 1e-12)),
                                   losses=int(np.sum(np.array(differences) < -1e-12)))
    receipt = dict(status='passed', n=n, independent_saved_count_recomputation=True,
                   sources={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.py', '.npz', '.pth')},
                   groups=groups, comparisons=comparison, prior_support_comparisons=prior_comparison,
                   cells_vs_validated_ls=victories,
                   diagnostics=diagnostic, goal_achieved=False,
                   scope='Frozen-backbone pilot. No threshold or checkpoint selected on this test set.')
    (out/'independent_audit.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in ('status', 'comparisons', 'cells_vs_validated_ls', 'diagnostics')}, indent=2))


if __name__ == '__main__':
    main()
