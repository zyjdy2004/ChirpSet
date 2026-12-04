"""Same-data from-scratch trainable FrFT/set mechanism experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
import frft_set_model as model_source
from frft_set_model import FrFTSetNet, observation_queries
from conditional_set import conditional_loss
from conditional_residual import predict, score_predictions, residual_features
from set_experiment import batch_data
from pilot import dump, digest


def source_hashes():
    folder = Path(__file__).parent
    return {name: digest(folder/name) for name in ('frft_set_model.py', 'frft_set_experiment.py',
        'frft_set_protocol.json', 'conditional_residual.py', 'conditional_set.py', 'set_model.py')}


def state_hash(model, exclude_orders=False):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if exclude_orders and name == 'frft.orders':
            continue
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prepare(out, original):
    out.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'validation'):
        path = out/(split+'_queries.npz')
        assert not path.exists(), 'Preserve existing prepared data'
        source = original/(split+'_queries.npz')
        old = np.load(source)
        data = {k: old[k] for k in ('signals', 'truth', 'k', 'snr', 'groups')}
        parameters, bases, masks = [], [], []
        started = time.monotonic()
        for first in range(0, len(data['k']), 64):
            # Only raw observations enter the observation-only initializer.
            x = torch.as_tensor(data['signals'][first:first+64], device='cuda', dtype=torch.complex64)
            p, base, valid = observation_queries(x)
            parameters.append(p.cpu().numpy()); bases.append(base.cpu().numpy()); masks.append(valid.cpu().numpy())
        data.update(initial=np.concatenate(parameters), base=np.concatenate(bases), valid=np.concatenate(masks))
        np.savez_compressed(path, **data)
        dump(out/(split+'_queries.json'), dict(status='complete', n=len(data['k']), source_data_sha256=digest(source),
            data_sha256=digest(path), model_source_sha256=digest(model_source.__file__),
            sources=source_hashes(), seconds=time.monotonic()-started, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
            pretrained_weights_used=False, old_heatmaps_or_queries_used=False))
        print('PREPARED', split, len(data['k']), time.monotonic()-started, flush=True)


def verify(out):
    data = dict(np.load(out/'validation_queries.npz'))
    tensors = batch_data(data)
    x, p, base, valid, truth, k = [v[:2] for v in tensors]
    torch.manual_seed(741701)
    model = FrFTSetNet().cuda()
    torch.manual_seed(741701)
    fixed = FrFTSetNet(learn_orders=False).cuda()
    assert state_hash(model) == state_hash(fixed)
    original = model(x, p, base, valid)
    comparison = fixed(x, p, base, valid)
    for a, b in zip(original[-1], comparison[-1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    loss = conditional_loss(original, valid, truth, k)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    order_gradient = float(model.frft.orders.grad.abs().max())
    offset_gradient = float(model.offset[-1].weight.grad.abs().max())
    assert order_gradient > 1e-7 and offset_gradient > 0
    xn = x/x.abs().square().sum(-1, keepdim=True).sqrt()
    phase, order = model.frft.kernel()
    _, _, partial, atoms, amp = residual_features(xn, p, valid, True)
    c = (atoms.conj()*partial).sum(-1)
    observed = model.frft.transform(xn, phase)
    features = model.frft.query_features(observed, atoms, amp, c.conj()/c.abs().clamp_min(1e-6), phase, order)
    torch.testing.assert_close(features[..., 0], c.abs()[..., None].expand_as(features[..., 0]), atol=2e-5, rtol=2e-5)
    full_coherence_error = float((features[..., 0]-c.abs()[..., None]).abs().max())
    order_variation = float(features[..., 3:9].var(dim=2).max())
    assert order_variation > 1e-6
    template = model.frft.transform(atoms, phase)
    residual_spectrum = observed-(template*amp[..., None, None]).sum(1)
    partial_from_linearity = residual_spectrum[:, None]+template*amp[..., None, None]
    torch.testing.assert_close(partial_from_linearity, model.frft.transform(partial, phase), atol=2e-5, rtol=2e-5)
    # Use nonzero query updates for the invariance tests.
    with torch.no_grad():
        for layer in model.offset:
            layer.weight.normal_(0, .01)
    model.eval()
    with torch.no_grad():
        output = model(x, p, base, valid)[-1]
        shifted = model(x*2.3*np.exp(1.37j), p, base, valid)[-1]
        perm = torch.randperm(32, device=x.device)
        reordered = model(x, p[:, perm], base[:, perm], valid[:, perm])[-1]
    for a, b in zip(output, shifted):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    for j in range(2):
        torch.testing.assert_close(output[j][:, perm], reordered[j], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(output[2], reordered[2], atol=1e-4, rtol=1e-4)
    # Benchmark the unchanged effective minibatch before scheduling training.
    del fixed, original, comparison, loss, phase, order, features, template, observed, partial_from_linearity
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model.train(); batch = [v[:64] for v in tensors]
    times = []
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); started = time.monotonic()
        x, p, base, valid, truth, k = batch
        loss = conditional_loss(model(x, p, base, valid), valid, truth, k)
        loss.backward(); torch.cuda.synchronize()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        times.append(time.monotonic()-started)
    report = dict(status='passed', parameters=sum(v.numel() for v in model.parameters()),
        equal_initial_state_and_outputs=True, finite_gradients=True, max_order_gradient=order_gradient,
        max_offset_gradient=offset_gradient, full_coherence_invariance_error=full_coherence_error,
        weighted_features_order_variation=order_variation, partial_signal_transform_identity=True,
        scale_phase_invariance=True, permutation_equivariance=True, batch64_seconds=times,
        peak_memory_bytes=torch.cuda.max_memory_allocated(), sources=source_hashes(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(out/'verification.json', report)
    print(json.dumps(report, indent=2), flush=True)


def interval_for(out, variant):
    if variant != 'matched':
        return (.5, 1.5)
    record = torch.load(out/'learned/model.pth', map_location='cpu', weights_only=False)
    assert record['sources'] == source_hashes()
    orders = record['model']['frft.orders']
    return (float(orders.min()), float(orders.max()))


def train(out, variant):
    protocol = json.loads(Path(__file__).with_name('frft_set_protocol.json').read_text())
    checks = json.loads((out/'verification.json').read_text())
    assert checks['status'] == 'passed' and checks['sources'] == source_hashes()
    target = out/variant
    target.mkdir(exist_ok=True)
    assert not (target/'model.pth').exists(), 'Preserve existing trained weights'
    dataset = [batch_data(dict(np.load(out/(s+'_queries.npz')))) for s in ('train', 'validation')]
    interval = interval_for(out, variant)
    torch.manual_seed(741701)
    model = FrFTSetNet(learn_orders=variant == 'learned', interval=interval).cuda()
    initialization = dict(shared_state_sha256=state_hash(model, True), full_state_sha256=state_hash(model),
        interval=list(interval), variant=variant, protocol=protocol,
        data_sha256={s: digest(out/(s+'_queries.npz')) for s in ('train', 'validation')}, sources=source_hashes(),
        parameters=sum(v.numel() for v in model.parameters()), trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad))
    dump(target/'initialization.json', initialization)
    parameters = [v for name, v in model.named_parameters() if name != 'frft.orders']
    optimizer = torch.optim.AdamW([dict(params=parameters, lr=3e-4, weight_decay=1e-4),
        dict(params=[model.frft.orders], lr=1e-4, weight_decay=0.)])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=3e-5)
    generator = torch.Generator(device='cuda').manual_seed(741702)
    history, best, started = [], float('inf'), time.monotonic()
    for epoch in range(40):
        model.train(); total = 0.
        order = torch.randperm(len(dataset[0][0]), device='cuda', generator=generator)
        batch_hash = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        for ix in order.split(64):
            x, p, base, valid, truth, k = [v[ix] for v in dataset[0]]
            loss = conditional_loss(model(x, p, base, valid), valid, truth, k)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            optimizer.step()
            if variant == 'learned':
                with torch.no_grad():
                    model.frft.orders.clamp_(.25, 1.75)
            total += float(loss)*len(ix)
        scheduler.step()
        _, _, _, vl = predict(model, dataset[1])
        row = dict(epoch=epoch+1, train_loss=total/len(dataset[0][0]), validation_loss=vl,
            interval=[float(model.frft.orders.min()), float(model.frft.orders.max())], batch_sha256=batch_hash,
            seconds=time.monotonic()-started)
        history.append(row); dump(target/'history.json', history); print(json.dumps(row), flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, validation_loss=vl,
                variant=variant, initial_interval=list(interval), sources=source_hashes(),
                initialization=initialization), target/'model.pth')
    dump(target/'done.json', dict(status='complete', best_validation_loss=best, seconds=time.monotonic()-started,
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), variant=variant, sources=source_hashes()))
    evaluate(out, variant)


def evaluate(out, variant):
    target = out/variant
    record = torch.load(target/'model.pth', map_location='cpu', weights_only=False)
    assert record['sources'] == source_hashes()
    model = FrFTSetNet(learn_orders=variant == 'learned', interval=record['initial_interval']).cuda()
    model.load_state_dict(record['model'])
    data = dict(np.load(out/'validation_queries.npz'))
    p, q, pi, loss = predict(model, batch_data(data))
    report, rows, masks, confidence = score_predictions(data, p, q, pi)
    np.savez_compressed(target/'validation_predictions.npz', parameters=p, quality=q, cardinality=pi,
        confidence=confidence, **{k+'_counts': v for k, v in rows.items()}, **{k+'_selected': v for k, v in masks.items()})
    dump(target/'validation_summary.json', dict(status='complete', variant=variant, metrics=report,
        epoch=record['epoch'], evaluated_loss=loss, checkpoint_sha256=digest(target/'model.pth'),
        orders=record['model']['frft.orders'].tolist(), sources=source_hashes()))
    print('VALIDATION', json.dumps(dict(variant=variant, epoch=record['epoch'], metrics=report['micro'])), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['prepare', 'verify', 'train', 'evaluate'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--original', type=Path)
    ap.add_argument('--variant', choices=['learned', 'fixed', 'matched'])
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.mode == 'prepare':
        prepare(a.out, a.original)
    elif a.mode == 'verify':
        verify(a.out)
    elif a.mode == 'train':
        train(a.out, a.variant)
    else:
        evaluate(a.out, a.variant)


if __name__ == '__main__':
    main()
