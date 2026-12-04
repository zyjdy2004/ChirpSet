"""Development-only complete-support search with frozen learned proposals."""
from pathlib import Path
import argparse
import json
import os
import time
import numpy as np
import torch
from coherent_support_search import search
from pilot import dump, digest


def sources():
    folder = Path(__file__).parent
    return {name: digest(folder/name) for name in ('coherent_set_evidence.py', 'coherent_support_search.py',
        'verify_coherent_support_search.py', 'coherent_search_experiment.py', 'coherent_search_protocol.json')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variant', choices=['evidence_multistart', 'evidence_beam', 'least_squares_beam'], required=True)
    a = ap.parse_args(); a.out.mkdir(exist_ok=True, parents=True)
    check = json.loads((a.out/'verification.json').read_text())
    assert check['status'] == 'passed' and check['sources'] == sources()
    protocol = json.loads(Path(__file__).with_name('coherent_search_protocol.json').read_text())
    target = a.out/a.variant; target.mkdir(exist_ok=True)
    assert not (target/'supports.npz').exists(), 'Preserve completed search'
    data = dict(np.load(a.models/'validation_queries.npz'))
    prediction = dict(np.load(a.models/'learned/validation_predictions.npz'))
    p = prediction['parameters']
    assert np.isfinite(p).all() and p.shape == (512, 32, 2)
    setting = protocol['search']; results = {}
    started = time.monotonic()
    for first in range(0, len(p), setting['batch_size']):
        signal = torch.as_tensor(data['signals'][first:first+setting['batch_size']], device='cuda')
        positions = torch.as_tensor(p[first:first+setting['batch_size']], device='cuda')
        result = search(signal, positions, a.variant, protocol['evidence']['amplitude_to_noise_variance_ratios'],
            width=setting['width'], maximum=setting['maximum_count'])
        assert result.pop('evaluations_per_record') == setting['support_evaluations_per_record']
        for key, value in result.items():
            results.setdefault(key, []).append(value.cpu().numpy())
        if (first+len(signal)) % 64 == 0:
            print(json.dumps(dict(variant=a.variant, completed=first+len(signal), seconds=time.monotonic()-started)), flush=True)
    np.savez_compressed(target/'supports.npz', **{key: np.concatenate(value) for key, value in results.items()})
    dump(target/'done.json', dict(status='complete', sources=sources(), protocol=protocol,
        input_sha256=digest(a.models/'validation_queries.npz'), predictions_sha256=digest(a.models/'learned/validation_predictions.npz'),
        checkpoint_sha256=digest(a.models/'learned/model.pth'), output_sha256=digest(target/'supports.npz'),
        seconds=time.monotonic()-started, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        support_evaluations_per_record=setting['support_evaluations_per_record'],
        scope='Fixed learned proposals. No new learning, refinement, test signals, or truth used by search.'))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
