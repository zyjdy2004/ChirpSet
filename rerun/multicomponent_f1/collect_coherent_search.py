"""Score and archive matched-budget support search on reused development data."""
from pathlib import Path
import argparse
import json
import math
import shutil
import zipfile
import numpy as np
from coherent_search_experiment import sources
from field_ls_control import evaluate as evaluate_ls
from ls_detection import select_order
from audit_set_results import count, summary
from collect_global_field import replay as replay_original
from collect_association_set import independent_ratio
from pilot import dump, digest


def group_metrics(rows, data):
    masks = dict(signal=data['k'] > 0, noise=data['k'] == 0,
        middle=(data['k'] > 0)&(data['snr'] >= -5)&(data['snr'] <= 5),
        high=(data['k'] > 0)&(data['snr'] >= 5), low=(data['k'] > 0)&(data['snr'] < -5))
    result = {name: summary(rows[mask]) for name, mask in masks.items()}
    result['noise']['nonempty'] = int((rows[masks['noise'], :2].sum(-1) > 0).sum())
    return result, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--ls', type=Path, required=True)
    a = ap.parse_args()
    protocol = json.loads(Path(__file__).with_name('coherent_search_protocol.json').read_text())
    verification = json.loads((a.out/'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['sources'] == sources()
    data = dict(np.load(a.models/'validation_queries.npz'))
    old = np.load(a.ls/'validation_queries.npz')
    for key in ('signals', 'truth', 'k', 'snr'):
        np.testing.assert_array_equal(data[key], old[key])
    p = np.load(a.models/'learned/validation_predictions.npz')['parameters']
    n, q, maximum, width = len(p), p.shape[1], protocol['search']['maximum_count'], protocol['search']['width']
    np.savez_compressed(a.out/'input.npz', **{key: data[key] for key in ('signals', 'truth', 'k', 'snr')}, parameters=p)
    metrics, rows, details, diagnoses = {}, {}, {}, {}
    h0, ii = data['k'] == 0, np.arange(n)
    for variant in protocol['variants']:
        folder = a.out/variant
        done = json.loads((folder/'done.json').read_text())
        assert done['status'] == 'complete' and done['sources'] == sources() and done['protocol'] == protocol
        assert done['input_sha256'] == digest(a.models/'validation_queries.npz')
        assert done['predictions_sha256'] == digest(a.models/'learned/validation_predictions.npz')
        assert done['checkpoint_sha256'] == digest(a.models/'learned/model.pth')
        assert done['output_sha256'] == digest(folder/'supports.npz')
        assert done['support_evaluations_per_record'] == protocol['search']['support_evaluations_per_record']
        fit = dict(np.load(folder/'supports.npz'))
        assert fit['indices'].shape == (n, maximum, width, maximum)
        assert np.isfinite(fit['log_evidence']).all() and np.isfinite(fit['rss']).all()
        assert (fit['rss'] >= 0).all() and (fit['rss'] <= 1+1e-10).all()
        truth_counts = np.empty((n, maximum, width, 5))
        positions = np.full((n, maximum, width, maximum, 2), np.nan)
        for k in range(1, maximum+1):
            supports = fit['indices'][:, k-1, :, :k]
            assert ((supports >= 0)&(supports < q)).all()
            assert (fit['indices'][:, k-1, :, k:] == -1).all()
            assert all(len(set(s)) == k for s in supports.reshape(-1, k))
            if variant != 'evidence_multistart':
                assert all(len({tuple(s) for s in example}) == width for example in supports)
            current = p[ii[:, None, None], supports]
            positions[:, k-1, :, :k] = current
            for b in range(n):
                for branch in range(width):
                    truth_counts[b, k-1, branch] = count(current[b, branch], data['truth'][b, :data['k'][b]])
        if variant == 'least_squares_beam':
            branch_by_k = fit['rss'].argmin(-1)
            paths = positions[ii[:, None], np.arange(maximum)[None], branch_by_k]
            rss = np.c_[np.ones(n), fit['rss'][ii[:, None], np.arange(maximum)[None], branch_by_k]]
            selection = evaluate_ls(data, dict(paths=paths, rss=rss))
            penalty = selection['validation_best_h0_at_most_two']['penalty']
            size = select_order(rss, penalty)
            chosen_branch = branch_by_k[ii, np.maximum(size-1, 0)]
            details[variant] = dict(penalty=penalty, curves=selection)
        else:
            prior = np.array([math.log(math.comb(q, k)) for k in range(1, maximum+1)])
            score = fit['log_evidence']-prior[None, :, None]
            flat = score.reshape(n, -1).argmax(-1)
            nonempty_score = score.reshape(n, -1)[ii, flat]
            cutoff = max(0., float(np.sort(nonempty_score[h0])[-3]))
            size = np.where(nonempty_score > cutoff, flat//width+1, 0)
            chosen_branch = flat % width
            details[variant] = dict(cutoff=cutoff, nonempty_score=nonempty_score.tolist(),
                uncalibrated_nonempty_h0=int((nonempty_score[h0] > 0).sum()))
        selected_rows = np.array([truth_counts[i, k-1, branch] if k else [0, 0, data['k'][i], 0, 0]
            for i, (k, branch) in enumerate(zip(size, chosen_branch))])
        metrics[variant], masks = group_metrics(selected_rows, data)
        rows[variant] = selected_rows
        curves = np.c_[np.zeros(n), truth_counts[..., 0].max(-1)]
        diagnoses[variant] = {}
        for name in ('signal', 'middle', 'high', 'low'):
            mask = masks[name]
            upper, _ = independent_ratio(curves[mask], data['k'][mask])
            diagnoses[variant][name] = dict(oracle_library_f1=upper,
                oracle_best_tp=int(curves[mask].max(-1).sum()),
                selected_tp=int(selected_rows[mask, 0].sum()))
        np.savez_compressed(folder/'scored.npz', counts=selected_rows, size=size, branch=chosen_branch,
            hypothesis_counts=truth_counts)
        dump(folder/'summary.json', dict(metrics=metrics[variant], selection=details[variant],
            truth_dependent_diagnostics=diagnoses[variant],
            diagnostic_scope='Truth selects support and count only for oracle diagnostics. Those values are not detector results.'))
    original, rows['original_network'], _ = replay_original(a.models/'learned', data)
    metrics['original_network'] = original
    ls_fit = dict(np.load(a.ls/'validation_ls.npz'))
    ls_report = evaluate_ls(data, ls_fit)
    penalty = ls_report['validation_best_h0_at_most_two']['penalty']
    size = select_order(ls_fit['rss'][:, :11], penalty)
    rows['original_LS10'] = np.array([count(ls_fit['paths'][i, k-1, :k] if k else np.empty((0, 2)), data['truth'][i, :data['k'][i]])
        for i, k in enumerate(size)])
    metrics['original_LS10'], _ = group_metrics(rows['original_LS10'], data)
    differences, gates = {}, {}
    for variant in protocol['variants']:
        differences[variant] = dict(signal=metrics[variant]['signal']['f1']-original['signal']['f1'],
            middle=metrics[variant]['middle']['f1']-original['middle']['f1'])
        gates[variant] = dict(signal_gain=differences[variant]['signal'] >= protocol['advance']['signal_gain_over_original_network'],
            middle_gain=differences[variant]['middle'] >= protocol['advance']['middle_gain_over_original_network'],
            h0_count=metrics[variant]['noise']['nonempty'] <= protocol['advance']['maximum_h0_nonempty_records'])
    beam_gain = metrics['evidence_beam']['signal']['f1']-metrics['evidence_multistart']['signal']['f1']
    report = dict(status='complete', metrics=metrics, differences_from_original=differences, conditions=gates,
        advance={key: all(value.values()) for key, value in gates.items()},
        beam_gain_over_multistart=beam_gain, beam_gate=beam_gain >= protocol['advance']['beam_gain_over_multistart'],
        original_ls_penalty=penalty, original_ls_curves=ls_report,
        truth_dependent_diagnostics=diagnoses, sources=sources(), collector_sha256=digest(__file__),
        identical_candidate_dictionary=True, matched_support_evaluation_budget=True,
        scope='Reused development observations and H0 screen only. Three controls all include frozen learned locations, so LS-beam is a hybrid control. Original raw-signal LS10 is separate. No new learned-model or independent-test result.')
    dump(a.out/'comparison.json', report)
    np.savez_compressed(a.out/'replayed_counts.npz', **rows)
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(a.out/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*protocol.json')):
            archive.write(path, path.relative_to(root))
        for name in ('model.py', 'gen_data_unified.py', 'rerun/gidlund_20261124/chirp_ls.py', 'rerun/gidlund_20261124/ls_detection.py'):
            archive.write(root/name, name)
    launches = a.out/'launches'; launches.mkdir(exist_ok=True)
    for path in (root/'results/gidlund_20261124/launches').glob('coherent_search_*'):
        shutil.copy2(path, launches/path.name)
    files = {p.relative_to(a.out).as_posix(): digest(p) for p in sorted(a.out.rglob('*'))
        if p.is_file() and p.name not in ('evidence_manifest.json', 'local_receipt.json')}
    dump(a.out/'evidence_manifest.json', dict(status='passed', files=files))
    print(json.dumps(dict(advance=report['advance'], beam_gain=beam_gain,
        metrics={name: dict(signal=v['signal']['f1'], middle=v['middle']['f1'], h0=v['noise']['nonempty'])
            for name, v in metrics.items()}, diagnostics=diagnoses), indent=2), flush=True)


if __name__ == '__main__':
    main()
