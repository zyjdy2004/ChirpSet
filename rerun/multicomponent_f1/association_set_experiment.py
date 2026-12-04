"""Controlled normalized finite-set training, inference and development scoring."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from scipy.stats import truncnorm
from association_set_model import AssociationSetNet, location_log_density, set_objective
from association_decision import sample_sets, action_library, matching_tp, ratio_policy
from frft_set_experiment import source_hashes, state_hash
from set_experiment import batch_data
from audit_set_results import count, summary
from pilot import dump, digest


def sources():
    return dict(source_hashes(), **{n: digest(Path(__file__).with_name(n)) for n in
        ('association_likelihood.py', 'association_decision.py', 'association_set_model.py',
         'association_set_experiment.py', 'association_set_protocol.json', 'set_experiment.py', 'pilot.py', 'audit_set_results.py')})


def verify(a):
    data = batch_data(dict(np.load(a.models/'validation_queries.npz')))
    x, p, base, valid, truth, k = [v[:4] for v in data]
    # Independent scipy bounded-density check, including means at boundaries.
    means = torch.tensor([[[0., 0.], [32., -68.], [-25., 60.]]], device='cuda', dtype=torch.float64, requires_grad=True)
    scales = torch.tensor([[[1., 4.], [3., 10.], [25., 100.]]], device='cuda', dtype=torch.float64, requires_grad=True)
    positions = torch.tensor([[[.2, 1.], [31., -67.], [-30., 58.], [10., -20.]]], device='cuda', dtype=torch.float64)
    actual = location_log_density(means, scales, positions)
    expected = np.zeros((1, 3, 4))
    for i in range(3):
        for d, limit in enumerate((32., 68.)):
            mu, sd = float(means[0, i, d]), float(scales[0, i, d])
            expected[0, i] += truncnorm.logpdf(positions[0, :, d].cpu().numpy(), (-limit-mu)/sd, (limit-mu)/sd, loc=mu, scale=sd)
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected, atol=1e-10, rtol=1e-12)
    actual.sum().backward()
    differences = {}
    for name, parameter, ix in (('mean', means, (0, 1, 0)), ('scale', scales, (0, 2, 1))):
        analytic = float(parameter.grad[ix]); old = float(parameter[ix]); values = []
        with torch.no_grad():
            for delta in (-1e-5, 1e-5):
                parameter[ix] = old+delta
                values.append(float(location_log_density(means, scales, positions).sum()))
            parameter[ix] = old
        numerical = (values[1]-values[0])/2e-5
        np.testing.assert_allclose(analytic, numerical, atol=2e-7, rtol=2e-6)
        differences[name] = dict(analytic=analytic, numerical=numerical)
    states, gradients = [], {}
    for variant in ('maximum', 'marginal'):
        torch.manual_seed(741701); model = AssociationSetNet().cuda()
        states.append(state_hash(model))
        out = model(x, p, base, valid)
        loss = set_objective(out, truth, k, variant)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        gradients[variant] = {name: float(value.grad.abs().max()) for name, value in
            (('slot_weight', model.slot_weight.weight), ('location_scale', model.location_scale.weight),
             ('offset', model.offset[-1].weight), ('orders', model.frft.orders), ('count', model.count[-1].weight))}
        assert all(v > 1e-10 for v in gradients[variant].values())
    assert len(set(states)) == 1
    with torch.no_grad():
        for layer in model.offset:
            layer.weight.normal_(0, .003)
        model.slot_weight.weight.normal_(0, .02); model.location_scale.weight.normal_(0, .02)
        original = model(x, p, base, valid)
        changed = model(x*2.3*np.exp(1.37j), p, base, valid)
        permutation = torch.randperm(32, device='cuda')
        permuted = model(x, p[:, permutation], base[:, permutation], valid[:, permutation])
        for left, right in zip(original, changed):
            torch.testing.assert_close(left, right, atol=1e-4, rtol=1e-4)
        for j in (0, 1, 2):
            torch.testing.assert_close(original[j][:, permutation], permuted[j], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(original[-1], permuted[-1], atol=1e-4, rtol=1e-4)
        marginal = set_objective(original, truth, k, 'marginal')
        maximum = set_objective(original, truth, k, 'maximum')
        assert float(marginal) <= float(maximum)+1e-6
    del out, loss, original, changed, permuted
    model.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x, p, base, valid, truth, k = [v[:64] for v in data]
    torch.cuda.synchronize(); started = time.monotonic()
    set_objective(model(x, p, base, valid), truth, k).backward(); torch.cuda.synchronize()
    result = dict(status='passed', sources=sources(), same_initial_tensors=True,
        parameters=sum(v.numel() for v in model.parameters()), bounded_density_equal_scipy=True,
        density_finite_differences=differences, gradients=gradients, phase_scale_invariance=True,
        query_permutation_equivariance=True, marginal_nll_no_greater_than_maximum=True,
        batch64_forward_backward_seconds=time.monotonic()-started,
        peak_memory_bytes=torch.cuda.max_memory_allocated(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json', result); print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def predict(model, data):
    model.eval(); outputs = [[] for _ in range(4)]; total = 0.
    for first in range(0, len(data[0]), 64):
        x, p, base, valid, truth, k = [v[first:first+64] for v in data]
        out = model(x, p, base, valid)
        total += float(set_objective(out, truth, k, 'marginal'))*len(x)
        for j, value in enumerate(out):
            outputs[j].append((value.softmax(-1) if j == 3 else value).cpu().numpy())
    return [np.concatenate(v) for v in outputs], total/len(data[0])


@torch.no_grad()
def evaluate(model, data, raw, target, protocol):
    output, loss = predict(model, data)
    means, scales, log_weights, pi = output
    settings = protocol['decision']; device = 'cuda'
    u_build = torch.quasirandom.SobolEngine(97, scramble=True, seed=settings['construction_sobol_seed']).draw(settings['construction_samples']).to(device)
    u_score = torch.quasirandom.SobolEngine(97, scramble=True, seed=settings['evaluation_sobol_seed']).draw(settings['evaluation_samples']).to(device)
    indices, curves, sampled_points, sampled_counts = [], [], [], []
    for first in range(0, len(means), settings['batch_size']):
        pp, sd, w, pr = [torch.as_tensor(v[first:first+settings['batch_size']], device=device) for v in output]
        design, design_count = sample_sets(pp, sd, w, pr, u_build)
        library, _ = action_library(pp, design, design_count, settings['maximum_actions'])
        score, score_count = sample_sets(pp, sd, w, pr, u_score)
        curve = [pp.new_zeros(len(pp))]
        for m in range(1, library.shape[-1]+1):
            actions = pp.gather(1, library[:, :m, None].expand(-1, -1, 2))[:, None]
            curve.append(matching_tp(actions, score, score_count)[:, 0].float().mean(-1))
        indices.append(library.cpu().numpy()); curves.append(torch.stack(curve, -1).cpu().numpy())
        sampled_points.append(score.cpu().numpy()); sampled_counts.append(score_count.cpu().numpy())
    indices, curves = np.concatenate(indices), np.concatenate(curves)
    sampled_points, sampled_counts = np.concatenate(sampled_points), np.concatenate(sampled_counts)
    ratio, size = ratio_policy(torch.as_tensor(curves, device=device),
        torch.as_tensor(sampled_counts.mean(-1), device=device, dtype=torch.float32))
    size = size.cpu().numpy(); selected = np.zeros(means.shape[:2], bool)
    for i, n in enumerate(size):
        selected[i, indices[i, :n]] = True
    rows = np.array([count(p[mask], gt[:k]) for p, mask, gt, k in zip(means, selected, raw['truth'], raw['k'])])
    masks = dict(signal=raw['k'] > 0, noise=raw['k'] == 0,
        middle=(raw['k'] > 0)&(raw['snr'] >= -5)&(raw['snr'] <= 5),
        high=(raw['k'] > 0)&(raw['snr'] >= 5), low=(raw['k'] > 0)&(raw['snr'] < -5))
    metrics = {name: summary(rows[mask]) for name, mask in masks.items()}
    metrics['noise']['nonempty'] = int(selected[masks['noise']].any(-1).sum())
    surplus = (2*curves[:, 1:]-ratio*np.arange(1, curves.shape[-1])).max(-1)
    np.savez_compressed(target/'validation_predictions.npz', means=means, scales=scales, log_weights=log_weights,
        cardinality=pi, library=indices, expected_tp=curves, expected_count=sampled_counts.mean(-1),
        selected=selected, counts=rows, size=size, ratio=ratio, nonempty_score=surplus)
    np.savez_compressed(target/'posterior_samples.npz', points=sampled_points, counts=sampled_counts)
    dump(target/'validation_summary.json', dict(status='complete', metrics=metrics, loss=loss, ratio=ratio,
        checkpoint_sha256=digest(target/'model.pth'), posterior_expected_count=float((pi*np.arange(11)).sum(-1).mean()),
        sampled_expected_count=float(sampled_counts.mean()), source_sha256=sources(),
        scope='Development decision with independently constructed/evaluated action libraries. Ratio fitted from posterior predictions only. No independent H0 calibration.'))
    print('VALIDATION', json.dumps(metrics), flush=True)


def train(a):
    check = json.loads((a.out/'verification.json').read_text())
    assert check['status'] == 'passed' and check['sources'] == sources()
    protocol = json.loads(Path(__file__).with_name('association_set_protocol.json').read_text())
    target = a.out/a.variant; target.mkdir(exist_ok=True)
    assert not (target/'model.pth').exists(), 'Preserve existing trained models'
    raw = [dict(np.load(a.models/(s+'_queries.npz'))) for s in ('train', 'validation')]
    training, validation = [batch_data(v) for v in raw]
    torch.manual_seed(741701); model = AssociationSetNet().cuda()
    initial = dict(full_state_sha256=state_hash(model), sources=sources(), protocol=protocol,
        variant=a.variant, parameters=sum(v.numel() for v in model.parameters()),
        data_sha256={s: digest(a.models/(s+'_queries.npz')) for s in ('train', 'validation')})
    dump(target/'initialization.json', initial)
    other = [v for name, v in model.named_parameters() if name != 'frft.orders']
    optimizer = torch.optim.AdamW([dict(params=other, lr=3e-4, weight_decay=1e-4),
        dict(params=[model.frft.orders], lr=1e-4, weight_decay=0.)])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=3e-5)
    generator = torch.Generator(device='cuda').manual_seed(741702)
    reference = json.loads((a.models/'learned/history.json').read_text())
    history, best, start = [], float('inf'), time.monotonic()
    for epoch in range(40):
        model.train(); total = 0.
        order = torch.randperm(len(training[0]), device='cuda', generator=generator)
        batch_hash = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        assert batch_hash == reference[epoch]['batch_sha256']
        for ix in order.split(64):
            x, p, base, valid, truth, k = [v[ix] for v in training]
            loss = set_objective(model(x, p, base, valid), truth, k, a.variant)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            optimizer.step(); total += float(loss)*len(ix)
        scheduler.step(); _, vl = predict(model, validation)
        row = dict(epoch=epoch+1, train_loss=total/len(training[0]), validation_loss=vl,
            batch_sha256=batch_hash, seconds=time.monotonic()-start)
        history.append(row); dump(target/'history.json', history); print(json.dumps(row), flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, validation_loss=vl,
                sources=sources(), initialization=initial), target/'model.pth')
    record = torch.load(target/'model.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(record['model']); evaluate(model, validation, raw[1], target, protocol)
    dump(target/'done.json', dict(status='complete', sources=sources(), seconds=time.monotonic()-start,
        epoch=record['epoch'], gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'train'], required=True)
    ap.add_argument('--variant', choices=['maximum', 'marginal'], default='marginal')
    ap.add_argument('--models', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    (verify if a.mode == 'verify' else train)(a)
