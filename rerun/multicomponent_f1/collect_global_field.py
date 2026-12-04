"""Audit finished full-field controls without rerunning network inference.

The two full-field networks have identical initial tensors and data flow.
Older architectures are reference performance, not identical-capacity controls.
This is development screening, never a fresh-test superiority claim.
"""
from pathlib import Path
import argparse
import json
import shutil
import zipfile
import numpy as np
import torch
from global_field_experiment import sources
from audit_set_results import count, summary
from micro_set_decision import project, optimal_cutoff
from pilot import dump, digest


def replay(folder, data):
    prediction = np.load(folder/'validation_predictions.npz')
    parameters = prediction['parameters']
    quality, cardinality = prediction['quality'], prediction['cardinality']
    assert np.isfinite(parameters).all() and np.isfinite(quality).all()
    np.testing.assert_allclose(cardinality.sum(-1), 1, atol=1e-6)
    confidence = (project(quality)*cardinality[:, None]).sum(-1)
    np.testing.assert_allclose(confidence, prediction['confidence'], atol=1e-6)
    expected = float((cardinality*np.arange(cardinality.shape[-1])).sum())
    cutoff, _ = optimal_cutoff(confidence[data['valid']], expected)
    selected = (confidence > cutoff)&data['valid']
    np.testing.assert_array_equal(selected, prediction['micro_selected'])
    rows = np.array([count(p[m], gt[:k]) for p, m, gt, k in
        zip(parameters, selected, data['truth'], data['k'])])
    np.testing.assert_allclose(rows, prediction['micro_counts'], atol=1e-8)
    masks = dict(signal=data['k'] > 0, noise=data['k'] == 0,
        middle=(data['k'] > 0)&(data['snr'] >= -5)&(data['snr'] <= 5),
        high=(data['k'] > 0)&(data['snr'] >= 5),
        low=(data['k'] > 0)&(data['snr'] < -5))
    metrics = {name: summary(rows[mask]) for name, mask in masks.items()}
    metrics['noise']['nonempty'] = int(selected[masks['noise']].any(-1).sum())
    report = json.loads((folder/'validation_summary.json').read_text())
    for name in masks:
        np.testing.assert_allclose(metrics[name]['f1'], report['metrics']['micro'][name]['f1'])
    assert report['checkpoint_sha256'] == digest(folder/'model.pth')
    return metrics, rows, cutoff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--field', type=Path, required=True)
    ap.add_argument('--original', type=Path, required=True)
    a = ap.parse_args()
    protocol = json.loads(Path(__file__).with_name('global_field_protocol.json').read_text())
    reference_stream = json.loads((a.field/'learned/history.json').read_text())
    data = dict(np.load(a.field/'validation_queries.npz'))
    original_data = np.load(a.original/'validation_queries.npz')
    for key in ('signals', 'truth', 'k', 'snr', 'valid'):
        np.testing.assert_array_equal(data[key], original_data[key])
    data_hashes = {s: digest(a.field/(s+'_queries.npz')) for s in ('train', 'validation')}
    verification = json.loads((a.out/'verification.json').read_text())
    assert verification['sources'] == sources() and verification['status'] == 'passed'
    metrics, rows, cutoffs, init_hashes, parameter_counts = {}, {}, {}, [], []
    for variant in ('fixed', 'adaptive'):
        folder = a.out/variant
        done = json.loads((folder/'done.json').read_text())
        init = json.loads((folder/'initialization.json').read_text())
        assert done['status'] == 'complete' and done['sources'] == sources()
        assert init['sources'] == sources() and init['data_sha256'] == data_hashes
        assert init['protocol'] == protocol
        init_hashes.append(init['full_state_sha256'])
        parameter_counts.append(init['parameters'])
        history = json.loads((folder/'history.json').read_text())
        assert len(history) == protocol['training']['epochs']
        assert [r['batch_sha256'] for r in history] == [r['batch_sha256'] for r in reference_stream]
        assert all(np.isfinite(r['train_loss']) and np.isfinite(r['validation_loss']) for r in history)
        checkpoint = torch.load(folder/'model.pth', map_location='cpu', weights_only=False)
        assert checkpoint['sources'] == sources() and checkpoint['initialization'] == init
        assert checkpoint['epoch'] == min(history, key=lambda r: r['validation_loss'])['epoch']
        metrics[variant], rows[variant], cutoffs[variant] = replay(folder, data)
    assert len(set(init_hashes)) == len(set(parameter_counts)) == 1
    assert parameter_counts[0] == verification['parameters']
    for name, folder, source in (('original', a.original/'learned', original_data),
                                 ('field_initializer_only', a.field/'learned', data)):
        metrics[name], rows[name], cutoffs[name] = replay(folder, source)
    gates, differences = {}, {}
    for variant in ('fixed', 'adaptive'):
        m, old = metrics[variant], metrics['original']
        differences[variant] = dict(signal=m['signal']['f1']-old['signal']['f1'],
            middle=m['middle']['f1']-old['middle']['f1'])
        gates[variant] = dict(
            signal_gain=differences[variant]['signal'] >= protocol['advance']['signal_gain_over_original_frft_set'],
            middle_gain=differences[variant]['middle'] >= protocol['advance']['middle_gain_over_original_frft_set'],
            h0_count=m['noise']['nonempty'] <= protocol['advance']['maximum_h0_nonempty_records'])
    adaptation_gain = metrics['adaptive']['signal']['f1']-metrics['fixed']['signal']['f1']
    result = dict(status='complete', methods=metrics, cutoffs=cutoffs,
        changes_from_original=differences, conditions=gates,
        advance={k: all(v.values()) for k, v in gates.items()},
        adaptation_gain=adaptation_gain, adaptation_gate=adaptation_gain >= .005,
        identical_initialization_and_stream=True, independent_count_and_decision_replay=True,
        parameters=parameter_counts[0], sources=sources(), collector_sha256=digest(__file__),
        data_sha256=data_hashes,
        scope='Development screening on 512 reused observations. No independent PFA calibration, no test result, no claim of five-point gain over LS.')
    np.savez_compressed(a.out/'replayed_counts.npz', **rows)
    dump(a.out/'comparison.json', result)
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(a.out/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*protocol.json')):
            archive.write(path, path.relative_to(root))
        for name in ('model.py', 'gen_data_unified.py', 'rerun/gidlund_20261124/chirp_ls.py'):
            archive.write(root/name, name)
    launches = a.out/'launches'; launches.mkdir(exist_ok=True)
    for path in (root/'results/gidlund_20261124/launches').glob('global_field_*'):
        shutil.copy2(path, launches/path.name)
    files = {p.relative_to(a.out).as_posix(): digest(p) for p in sorted(a.out.rglob('*'))
        if p.is_file() and p.name not in ('evidence_manifest.json', 'local_receipt.json')}
    dump(a.out/'evidence_manifest.json', dict(status='passed', files=files))
    print(json.dumps({k: v for k, v in result.items() if k not in ('sources', 'data_sha256')}, indent=2))


if __name__ == '__main__':
    main()
