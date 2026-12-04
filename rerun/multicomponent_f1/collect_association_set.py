"""Independently replay every saved set action with SciPy and freeze evidence.

No inference, refitting, threshold search, or new observations are performed.
The posterior risk is checked separately from the true development F1.
"""
from pathlib import Path
import argparse
import json
import shutil
import time
import zipfile
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from association_set_experiment import sources
from audit_set_results import count, summary
from collect_global_field import replay as replay_original
from pilot import dump, digest


def independent_ratio(curves, expected_count):
    """Bisection on the fractional-programming residual, not Dinkelbach."""
    sizes = np.arange(curves.shape[1])
    low, high = 0., 1.
    for _ in range(60):
        value = (low+high)/2
        residual = (2*curves-value*sizes).max(1).sum()-value*expected_count.sum()
        if residual > 0:
            low = value
        else:
            high = value
    value = (low+high)/2
    return value, (2*curves-value*sizes).argmax(1)


def replay(folder, data, model_folder=None):
    p = dict(np.load(folder/'validation_predictions.npz'))
    s = dict(np.load(folder/'posterior_samples.npz'))
    report = json.loads((folder/'validation_summary.json').read_text())
    assert report['checkpoint_sha256'] == digest((model_folder or folder)/'model.pth')
    if model_folder:
        assert report['matching_dtype'] == 'float64'
        assert report['correction_source_sha256'] == digest(Path(__file__).with_name('replay_association_decision.py'))
    assert report['source_sha256'] == sources()
    for array in list(p.values())+list(s.values()):
        assert np.isfinite(array).all()
    n, q, _ = p['means'].shape
    assert n == len(data['k']) and q == 32
    np.testing.assert_array_equal(np.sort(p['library'], axis=1), np.tile(np.arange(q), (n, 1)))
    np.testing.assert_allclose(p['cardinality'].sum(-1), 1, atol=1e-6)
    assert (p['scales'] > 0).all() and (p['cardinality'] >= 0).all()
    assert (abs(p['means']) <= [32., 68.]).all()
    assert (abs(s['points']) <= [32., 68.]).all()
    assert ((s['counts'] >= 0)&(s['counts'] <= 10)).all()
    np.testing.assert_allclose(p['expected_count'], s['counts'].mean(-1), atol=0, rtol=0)
    # Double precision, no dummy rows or columns, and the existing distance
    # minimization followed by tolerance. All sizes, all posterior samples.
    curves = np.zeros_like(p['expected_tp'], dtype=np.float64)
    started = time.monotonic()
    fingerprint = dict(collector_sha256=digest(__file__),
        predictions_sha256=digest(folder/'validation_predictions.npz'),
        samples_sha256=digest(folder/'posterior_samples.npz'))
    risk_receipt = folder/'posterior_risk_receipt.json'
    risk_previously_verified = risk_receipt.exists() and json.loads(risk_receipt.read_text()) == fingerprint
    if risk_previously_verified:
        curves = p['expected_tp'].astype(np.float64)
    for i in ([] if risk_previously_verified else range(n)):
        positions = p['means'][i, p['library'][i]].astype(np.float64)
        distances = np.linalg.norm((positions[None, :, None]-s['points'][i, :, None])/[64., 256.], axis=-1)
        for m in range(1, q+1):
            total = 0
            for distance, k in zip(distances[:, :m], s['counts'][i]):
                if k:
                    left, right = linear_sum_assignment(distance[:, :k])
                    total += int((distance[left, right] < .05).sum())
            curves[i, m] = total/len(s['counts'][i])
        if (i+1) % 128 == 0:
            print(json.dumps(dict(variant=folder.name, risk_replayed=i+1, seconds=time.monotonic()-started)), flush=True)
    error = np.abs(curves-p['expected_tp'])
    if error.max() != 0:
        dump(folder/'posterior_risk_discrepancy.json', dict(status='failed',
            cells=int((error != 0).sum()), max_error=float(error.max()),
            first_indices=np.argwhere(error != 0)[:20].tolist()))
        raise AssertionError('Saved posterior TP differs from independent SciPy replay')
    dump(risk_receipt, fingerprint)
    ratio, size = independent_ratio(curves, s['counts'].mean(-1))
    np.testing.assert_allclose(ratio, p['ratio'], atol=2e-7, rtol=0)
    np.testing.assert_array_equal(size, p['size'])
    selected = np.zeros((n, q), bool)
    for i, m in enumerate(size):
        selected[i, p['library'][i, :m]] = True
    np.testing.assert_array_equal(selected, p['selected'])
    np.testing.assert_allclose((2*curves[:, 1:]-float(p['ratio'])*np.arange(1, q+1)).max(-1),
        p['nonempty_score'], atol=0, rtol=0)
    rows = np.array([count(points[mask], truth[:k]) for points, mask, truth, k in
        zip(p['means'], selected, data['truth'], data['k'])])
    np.testing.assert_allclose(rows, p['counts'], atol=1e-8, rtol=0)
    masks = dict(signal=data['k'] > 0, noise=data['k'] == 0,
        middle=(data['k'] > 0)&(data['snr'] >= -5)&(data['snr'] <= 5),
        high=(data['k'] > 0)&(data['snr'] >= 5), low=(data['k'] > 0)&(data['snr'] < -5))
    metrics = {name: summary(rows[mask]) for name, mask in masks.items()}
    metrics['noise']['nonempty'] = int(selected[masks['noise']].any(-1).sum())
    for name in masks:
        for key, value in metrics[name].items():
            if value is not None:
                np.testing.assert_allclose(value, report['metrics'][name][key], atol=1e-8, rtol=0)
    diagnostics = dict(posterior_tp_exactly_replayed=True,
        ratio_replayed_with_independent_bisection=True, ratio=ratio,
        true_mean_count=float(data['k'].mean()),
        posterior_mean_count=float((p['cardinality']*np.arange(11)).sum(-1).mean()),
        sampled_mean_count=float(s['counts'].mean()),
        mean_output_count=float(size.mean()),
        median_scales=np.median(p['scales'], axis=(0, 1)).tolist(),
        count_argmax_accuracy=float((p['cardinality'].argmax(-1) == data['k']).mean()),
        count_nll=float(-np.log(p['cardinality'][np.arange(n), data['k']].clip(1e-30)).mean()),
        seconds=time.monotonic()-started)
    # Label-dependent diagnostics must never be used as detector predictions.
    true_curves = np.zeros((n, q+1))
    cover = np.zeros(n, dtype=int)
    for i, k in enumerate(data['k']):
        points = p['means'][i, p['library'][i]]
        for m in range(1, q+1):
            true_curves[i, m] = count(points[:m], data['truth'][i, :k])[0]
        if k:
            distance = np.linalg.norm((points[:, None]-data['truth'][i, :k])/[64., 256.], axis=-1)
            left, right = linear_sum_assignment((distance >= .05).astype(float))
            cover[i] = int((distance[left, right] < .05).sum())
    diagnostic_groups = {}
    for name in ('signal', 'middle', 'high', 'low'):
        mask = masks[name]
        oracle, _ = independent_ratio(true_curves[mask], data['k'][mask])
        c, total = int(cover[mask].sum()), int(data['k'][mask].sum())
        diagnostic_groups[name] = dict(
            actual_selected_tp=int(rows[mask, 0].sum()),
            posterior_selected_tp=float(curves[np.arange(n), size][mask].sum()),
            oracle_library_f1=oracle,
            all_candidate_maximum_cardinality_coverage=c,
            true_components=total,
            coverage_f1_upper_bound=2*c/max(c+total, 1))
    diagnostics['truth_dependent_diagnostics'] = diagnostic_groups
    diagnostics['diagnostic_scope'] = ('Oracle action-library selection and maximum-cardinality coverage use truth. '
        'They diagnose the fixed learned positions and library only and are not detector results or universal bounds.')
    dump(folder/'independent_replay.json', diagnostics)
    return metrics, rows, diagnostics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--only', choices=['maximum', 'marginal'], help='Audit one completed variant before collection')
    a = ap.parse_args()
    data = dict(np.load(a.models/'validation_queries.npz'))
    if a.only:
        assert json.loads((a.out/a.only/'done.json').read_text())['status'] == 'complete'
        metrics, _, diagnostics = replay(a.out/a.only/'audited_decision', data, a.out/a.only)
        print(json.dumps(dict(variant=a.only, metrics=metrics, diagnostics=diagnostics), indent=2), flush=True)
        return
    protocol = json.loads(Path(__file__).with_name('association_set_protocol.json').read_text())
    reference = json.loads((a.models/'learned/history.json').read_text())
    verification = json.loads((a.out/'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['sources'] == sources()
    data_hashes = {s: digest(a.models/(s+'_queries.npz')) for s in ('train', 'validation')}
    metrics, rows, diagnostics, hashes, parameters = {}, {}, {}, [], []
    for variant in ('maximum', 'marginal'):
        folder = a.out/variant
        done = json.loads((folder/'done.json').read_text())
        initial = json.loads((folder/'initialization.json').read_text())
        assert done['status'] == 'complete' and done['sources'] == sources()
        assert initial['sources'] == sources() and initial['protocol'] == protocol
        assert initial['data_sha256'] == data_hashes
        hashes.append(initial['full_state_sha256']); parameters.append(initial['parameters'])
        history = json.loads((folder/'history.json').read_text())
        assert len(history) == protocol['training']['epochs']
        assert [r['batch_sha256'] for r in history] == [r['batch_sha256'] for r in reference]
        assert all(np.isfinite(r['train_loss']) and np.isfinite(r['validation_loss']) for r in history)
        checkpoint = torch.load(folder/'model.pth', map_location='cpu', weights_only=False)
        assert checkpoint['sources'] == sources() and checkpoint['initialization'] == initial
        assert checkpoint['epoch'] == min(history, key=lambda r: r['validation_loss'])['epoch']
        metrics[variant], rows[variant], diagnostics[variant] = replay(folder/'audited_decision', data, folder)
    assert len(set(hashes)) == len(set(parameters)) == 1
    assert parameters[0] == verification['parameters']
    metrics['original'], rows['original'], _ = replay_original(a.models/'learned', data)
    gains, conditions = {}, {}
    for variant in ('maximum', 'marginal'):
        m, old = metrics[variant], metrics['original']
        gains[variant] = dict(signal=m['signal']['f1']-old['signal']['f1'], middle=m['middle']['f1']-old['middle']['f1'])
        conditions[variant] = dict(
            signal_gain=gains[variant]['signal'] >= protocol['advance']['signal_gain_over_original_frft_set'],
            middle_gain=gains[variant]['middle'] >= protocol['advance']['middle_gain_over_original_frft_set'],
            h0_count=m['noise']['nonempty'] <= protocol['advance']['maximum_h0_nonempty_records'])
    difference = metrics['marginal']['signal']['f1']-metrics['maximum']['signal']['f1']
    result = dict(status='complete', methods=metrics, diagnostics=diagnostics, gains_from_original=gains,
        conditions=conditions, advance={k: all(v.values()) for k, v in conditions.items()},
        marginalization_gain=difference, marginalization_gate=difference >= .005,
        identical_initialization_and_stream=True, independent_posterior_risk_decision_and_count_replay=True,
        parameters=parameters[0], sources=sources(), data_sha256=data_hashes,
        collector_sha256=digest(__file__),
        scope='Reused development observations. No new test, no H0 calibration, no superiority claim over LS. Only the two association variants share the identical architecture and initialization.')
    dump(a.out/'comparison.json', result)
    np.savez_compressed(a.out/'replayed_counts.npz', **rows)
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(a.out/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*protocol.json')):
            archive.write(path, path.relative_to(root))
        for name in ('model.py', 'gen_data_unified.py', 'rerun/gidlund_20261124/chirp_ls.py'):
            archive.write(root/name, name)
    launches = a.out/'launches'; launches.mkdir(exist_ok=True)
    for path in (root/'results/gidlund_20261124/launches').glob('association_set_*'):
        shutil.copy2(path, launches/path.name)
    files = {p.relative_to(a.out).as_posix(): digest(p) for p in sorted(a.out.rglob('*'))
        if p.is_file() and p.name not in ('evidence_manifest.json', 'local_receipt.json')}
    dump(a.out/'evidence_manifest.json', dict(status='passed', files=files))
    print(json.dumps(dict(advance=result['advance'], conditions=conditions, marginalization_gain=difference,
        methods={v: dict(signal=m['signal']['f1'], middle=m['middle']['f1'], noise=m['noise']['nonempty'])
        for v, m in metrics.items()}), indent=2), flush=True)


if __name__ == '__main__':
    main()
