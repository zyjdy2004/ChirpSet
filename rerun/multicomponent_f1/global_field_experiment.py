"""From-scratch controls of learned conditional-posterior LFM inference."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from global_field_model import GlobalFieldSetNet
from frft_set_experiment import source_hashes, state_hash
from conditional_set import conditional_loss
from conditional_residual import predict, score_predictions
from set_experiment import batch_data
from pilot import dump, digest


def sources():
    return dict(source_hashes(), **{name: digest(Path(__file__).with_name(name)) for name in
        ('global_field_model.py', 'global_field_experiment.py', 'global_field_protocol.json',
         'adaptive_chirp_frame.py', 'pilot.py', 'micro_set_decision.py', 'set_experiment.py')})


def verify(a):
    from adaptive_chirp_frame import adjoint
    data = batch_data(dict(np.load(a.models/'validation_queries.npz')))
    x, p, base, valid, truth, k = [v[:2] for v in data]
    models = {}
    for name in ('fixed', 'adaptive'):
        torch.manual_seed(741701)
        models[name] = GlobalFieldSetNet(name).cuda()
    assert len({state_hash(v) for v in models.values()}) == 1
    with torch.no_grad():
        for left, right in zip(models['fixed'](x,p,base,valid)[-1], models['adaptive'](x,p,base,valid)[-1]):
            torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
    gradients = {}
    for name, model in models.items():
        loss = conditional_loss(model(x,p,base,valid),valid,truth,k)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        gradients[name] = dict(rate=float(model.rates.mapping[-1].weight.grad.abs().max()),
            proximal=float(model.proximal.update.weight.grad.abs().max()),
            attention=float(model.field_attention[-1].key.weight.grad.abs().max()),
            offset=float(model.offset[-1].weight.grad.abs().max()))
        assert gradients[name]['proximal'] > 1e-9 and gradients[name]['attention'] > 1e-9
    assert gradients['fixed']['rate'] == 0 and gradients['adaptive']['rate'] > 1e-9
    model = models['adaptive']
    with torch.no_grad():
        model.rates.mapping[-1].weight.normal_(0,.02)
        model.proximal.update.weight.normal_(0,.005)
        for layer in model.offset: layer.weight.normal_(0,.002)
        original, details = model(x,p,base,valid,details=True)
        shifted, shifted_details = model(x*2.3*np.exp(1.37j),p,base,valid,details=True)
        permutation = torch.randperm(p.shape[1],device='cuda')
        permuted = model(x,p[:,permutation],base[:,permutation],valid[:,permutation])[-1]
        for left,right in zip(original[-1],shifted[-1]):
            torch.testing.assert_close(left,right,atol=3e-4,rtol=3e-4)
        torch.testing.assert_close(details['rates'],shifted_details['rates'],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(details['coefficients']*np.exp(1.37j),shifted_details['coefficients'],atol=3e-5,rtol=3e-4)
        for j in (0,1): torch.testing.assert_close(original[-1][j][:,permutation],permuted[j],atol=3e-4,rtol=3e-4)
        torch.testing.assert_close(original[-1][2],permuted[2],atol=3e-4,rtol=3e-4)
        assert bool((details['rates'].diff(dim=-1)>0).all())
        torch.testing.assert_close(details['rates'][:,0],p.new_full((len(p),),-64.))
        torch.testing.assert_close(details['rates'][:,-1],p.new_full((len(p),),64.))
    # Verify the observation-to-rate predictor in float64. Its end-to-end
    # task gradient is tiny at initialization, so float32 differences of the
    # whole loss cannot resolve it reliably; no loose absolute pass criterion.
    import copy
    predictor = copy.deepcopy(model.rates).double()
    uniform = model.uniform_rates.double().expand(len(x),-1)
    normalized = x.to(torch.complex128)
    normalized = normalized/torch.linalg.vector_norm(normalized, dim=-1, keepdim=True)
    raw = adjoint(normalized, uniform)
    weight = torch.randn_like(uniform)
    def rate_objective():
        return ((predictor(raw,uniform)-uniform)*weight).mean()
    objective = rate_objective(); objective.backward()
    parameter = predictor.mapping[-1].weight
    ix = np.unravel_index(int(parameter.grad.abs().argmax()),tuple(parameter.shape))
    analytic = float(parameter.grad[ix]); value = float(parameter[ix]); values=[]
    with torch.no_grad():
        for delta in (-1e-5,1e-5):
            parameter[ix]=value+delta;values.append(float(rate_objective()))
        parameter[ix]=value
    numerical = (values[1]-values[0])/2e-5
    assert abs(analytic)>1e-7
    np.testing.assert_allclose(analytic,numerical,atol=1e-8,rtol=1e-5)
    del models,loss,objective,original,shifted,permuted,details,shifted_details,predictor,raw
    model.zero_grad(set_to_none=True); torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    x,p,base,valid,truth,k=[v[:64] for v in data]
    torch.cuda.synchronize();started=time.monotonic()
    conditional_loss(model(x,p,base,valid),valid,truth,k).backward()
    torch.cuda.synchronize()
    report=dict(status='passed',sources=sources(),identical_initialization=True,initial_outputs_equal=True,
        parameters=sum(v.numel() for v in model.parameters()),finite_gradients=gradients,
        scale_phase_permutation_invariance=True,bounded_ordered_rates=True,
        conditional_rate_finite_difference=dict(analytic=analytic,numerical=numerical),end_to_end_rate_gradient_nonzero=True,batch64_seconds=time.monotonic()-started,
        peak_memory_bytes=torch.cuda.max_memory_allocated(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json',report); print(json.dumps(report,indent=2),flush=True)


def train(a):
    protocol = json.loads(Path(__file__).with_name('global_field_protocol.json').read_text())
    checks = json.loads((a.out/'verification.json').read_text())
    assert checks['status'] == 'passed' and checks['sources'] == sources()
    target = a.out/a.variant; target.mkdir(exist_ok=True)
    assert not (target/'model.pth').exists(), 'Preserve existing runs'
    raw = [dict(np.load(a.models/(s+'_queries.npz'))) for s in ('train', 'validation')]
    training, validation = [batch_data(d) for d in raw]
    torch.manual_seed(741701); model = GlobalFieldSetNet(a.variant).cuda()
    initial = dict(full_state_sha256=state_hash(model), sources=sources(), protocol=protocol, variant=a.variant,
        data_sha256={s: digest(a.models/(s+'_queries.npz')) for s in ('train', 'validation')},
        parameters=sum(p.numel() for p in model.parameters()))
    dump(target/'initialization.json', initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=3e-5)
    generator = torch.Generator(device='cuda').manual_seed(741702)
    reference_history = json.loads((a.models/'learned/history.json').read_text())
    best, history, start = float('inf'), [], time.monotonic()
    for epoch in range(40):
        model.train(); total = 0.
        order = torch.randperm(len(training[0]), device='cuda', generator=generator)
        batch_hash = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        assert batch_hash == reference_history[epoch]['batch_sha256']
        for ix in order.split(64):
            x, p, base, valid, truth, k = [v[ix] for v in training]
            loss = conditional_loss(model(x, p, base, valid), valid, truth, k)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            optimizer.step(); total += float(loss)*len(ix)
        schedule.step(); _, _, _, vl = predict(model, validation)
        row = dict(epoch=epoch+1, train_loss=total/len(training[0]), validation_loss=vl,
            batch_sha256=batch_hash, seconds=time.monotonic()-start)
        history.append(row); dump(target/'history.json', history); print(json.dumps(row), flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, validation_loss=vl, sources=sources(), initialization=initial), target/'model.pth')
    checkpoint = torch.load(target/'model.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    p, q, pi, loss = predict(model, validation)
    metrics, rows, masks, confidence = score_predictions(raw[1], p, q, pi)
    np.savez_compressed(target/'validation_predictions.npz', parameters=p, quality=q, cardinality=pi,
        valid=raw[1]['valid'], micro_counts=rows['micro'], micro_selected=masks['micro'], confidence=confidence)
    dump(target/'validation_summary.json', dict(status='complete', metrics=metrics, epoch=checkpoint['epoch'],
        loss=loss, checkpoint_sha256=digest(target/'model.pth')))
    dump(target/'done.json', dict(status='complete', seconds=time.monotonic()-start, sources=sources(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print('VALIDATION', json.dumps(metrics['micro']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'train'], required=True)
    ap.add_argument('--variant', choices=['fixed', 'adaptive'], default='adaptive')
    ap.add_argument('--models', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    (verify if a.mode == 'verify' else train)(a)
