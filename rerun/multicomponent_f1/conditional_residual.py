"""Matched control: condition local evidence on joint complex-amplitude fitting."""
from pathlib import Path
import argparse
import json
import os
import time
import numpy as np
import torch
from pilot import dump, digest, counts, summarize
import conditional_set
from conditional_set import ConditionalSetDecoder, conditional_loss, select_conditional
from set_model import signal_features
from set_experiment import batch_data
from micro_set_decision import project, optimal_cutoff


def residual_features(signal, parameters, valid, return_partial=False):
    x = signal.to(torch.complex64)
    x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    t = (torch.arange(128, device=x.device)-64)/128
    atoms = torch.exp(2j*torch.pi*(parameters[..., 0, None]*t+.5*parameters[..., 1, None]*t.square()))/np.sqrt(128)
    atoms = atoms*valid[..., None]
    gram = atoms.conj()@atoms.transpose(-1, -2)
    raw_c = (atoms.conj()*x[:, None]).sum(-1)
    inv = torch.linalg.inv(gram+.05*torch.eye(parameters.shape[1], device=x.device))
    amplitude = (inv@raw_c[..., None])[..., 0]
    residual = x-(atoms*amplitude[..., None]).sum(1)
    partial = residual[:, None]+atoms*amplitude[..., None]
    c = (atoms.conj()*partial).sum(-1)
    phase_reference = c.conj()/c.abs().clamp_min(1e-6)
    features = []
    for df in (-1., 0., 1.):
        for dg in (-4., 0., 4.):
            modulation = torch.exp(-2j*torch.pi*(df*t+.5*dg*t.square()))
            z = (atoms.conj()*modulation*partial).sum(-1)*phase_reference
            features.extend([z.real, z.imag, z.abs()])
    for segment in (atoms.conj()*partial).chunk(4, -1):
        z = segment.sum(-1)*phase_reference
        features.extend([z.real, z.imag, z.abs()])
    variance = inv.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-6)
    features.extend([amplitude.abs(), variance/20, amplitude.abs().square()/variance,
        residual.abs().square().sum(-1, keepdim=True).expand_as(c.real), raw_c.abs()])
    f = torch.stack(features, -1)*valid[..., None]
    if return_partial:
        return f, gram.abs(), partial, atoms, amplitude
    return f, gram.abs()


class ResidualSetDecoder(ConditionalSetDecoder):
    def forward(self, signal, initial, base, valid):
        p = initial.clone()
        hidden = self.base(base)*valid[..., None]
        outputs = []
        for stage in range(self.stages):
            wave, gram = residual_features(signal, p, valid)
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave), pair, valid)
            p = p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.])
            p = p.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
            pooled = torch.cat(((hidden*valid[..., None]).sum(1)/valid.sum(1, keepdim=True).clamp_min(1),
                hidden.masked_fill(~valid[..., None], -1e4).amax(1)), -1)
            q = self.quality[stage](hidden).sigmoid()*valid[..., None]
            q = q*(torch.arange(33, device=q.device)[None, None, :] > 0)
            outputs.append((p, q, self.cardinality[stage](pooled)))
        return outputs


@torch.no_grad()
def predict(model, data):
    model.eval()
    ps, qs, pis, loss = [], [], [], 0.
    for first in range(0, len(data[0]), 64):
        x, p, base, valid, truth, k = [v[first:first+64] for v in data]
        output = model(x, p, base, valid)
        loss += float(conditional_loss(output, valid, truth, k))*len(x)
        ps.append(output[-1][0].cpu().numpy()); qs.append(output[-1][1].cpu().numpy())
        pis.append(output[-1][2].softmax(-1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(qs), np.concatenate(pis), loss/len(data[0])


def train(out, data_root):
    if (out/'residual.pth').exists():
        raise RuntimeError('Preserve existing trained weights')
    receipt = json.loads((out/'verification.json').read_text())
    assert receipt['status'] == 'passed' and receipt['source_sha256'] == digest(__file__)
    ts, vs = [batch_data(dict(np.load(data_root/(s+'_queries.npz')))) for s in ('train', 'validation')]
    torch.manual_seed(741306)
    model = ResidualSetDecoder().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=3e-5)
    generator = torch.Generator(device='cuda').manual_seed(741307)
    history, best, started = [], float('inf'), time.monotonic()
    for epoch in range(40):
        model.train(); total = 0.
        for ix in torch.randperm(len(ts[0]), device='cuda', generator=generator).split(64):
            x, p, base, valid, truth, k = [v[ix] for v in ts]
            loss = conditional_loss(model(x, p, base, valid), valid, truth, k)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            optimizer.step(); total += float(loss)*len(ix)
        scheduler.step(); _, _, _, vl = predict(model, vs)
        row = dict(epoch=epoch+1, train_loss=total/len(ts[0]), validation_loss=vl, seconds=time.monotonic()-started)
        history.append(row); dump(out/'history.json', history); print(json.dumps(row), flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, validation_loss=vl,
                source_sha256=digest(__file__), parent_source_sha256=digest(conditional_set.__file__),
                feature_source_sha256=digest(Path(__file__).with_name('set_model.py')),
                train_sha256=digest(data_root/'train_queries.npz'), validation_sha256=digest(data_root/'validation_queries.npz')),
                out/'residual.pth')
    dump(out/'done.json', dict(status='complete', best_validation_loss=best, seconds=time.monotonic()-started,
        parameters=sum(p.numel() for p in model.parameters()), gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def verify(out, data_root):
    """Check the changed algebra and differentiation, not comparative accuracy."""
    data = dict(np.load(data_root/'validation_queries.npz'))
    x, p, base, valid, truth, k = [v[:4] for v in batch_data(data)]
    torch.manual_seed(741306)
    control = ConditionalSetDecoder().cuda()
    torch.manual_seed(741306)
    model = ResidualSetDecoder().cuda()
    assert list(control.state_dict()) == list(model.state_dict())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, control.state_dict()[name], rtol=0, atol=0)
    n = sum(v.numel() for v in model.parameters())
    assert n == 423808
    f1, g1 = residual_features(x, p[:, :1], valid[:, :1])
    f0, g0 = signal_features(x, p[:, :1], valid[:, :1])
    torch.testing.assert_close(f1, f0, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(g1, g0, atol=2e-6, rtol=2e-5)
    f, gram, partial, atoms, amp = residual_features(x, p, valid, True)
    normalized = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    explicit = torch.stack([normalized-(atoms[:, torch.arange(p.shape[1], device=x.device) != j]*
        amp[:, torch.arange(p.shape[1], device=x.device) != j, None]).sum(1)
        for j in range(p.shape[1])], 1)
    torch.testing.assert_close(partial, explicit, atol=2e-6, rtol=2e-5)
    variable = p.detach().clone().requires_grad_()
    wave, _ = residual_features(x, variable, valid)
    wave.square().mean().backward()
    assert torch.isfinite(variable.grad).all() and variable.grad.abs().max() > 0
    output = model(x, p, base, valid)
    loss = conditional_loss(output, valid, truth, k)
    loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    assert model.offset[-1].weight.grad.abs().max() > 0
    # Exercise nonzero continuous updates as well as the zero-offset initializer.
    with torch.no_grad():
        for layer in model.offset:
            layer.weight.normal_(0, .01)
    model.eval()
    with torch.no_grad():
        original = model(x, p, base, valid)[-1]
        scaled = model(x*2.3*np.exp(1.37j), p, base, valid)[-1]
        perm = torch.randperm(p.shape[1], device=x.device)
        permuted = model(x, p[:, perm], base[:, perm], valid[:, perm])[-1]
    for a, b in zip(original, scaled):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
    for j in range(2):
        torch.testing.assert_close(original[j][:, perm], permuted[j], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(original[2], permuted[2], atol=3e-5, rtol=3e-5)
    dump(out/'verification.json', dict(status='passed', identical_initialization=True,
        parameters=n, one_query_feature_error=float((f1-f0).abs().max()),
        partial_signal_identity_error=float((partial-explicit).abs().max()),
        finite_waveform_parameter_gradients=True, finite_model_gradients=True,
        scale_phase_invariance=True, permutation_equivariance=True,
        source_sha256=digest(__file__), parent_source_sha256=digest(conditional_set.__file__),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print('RESIDUAL_SET_VERIFIED', flush=True)


def score_predictions(data, p, q, pi):
    confidence = (project(q)*pi[:, None, :]).sum(-1)
    expected = float((pi*np.arange(pi.shape[1])).sum())
    cutoff, objective = optimal_cutoff(confidence[data['valid']], expected)
    masks = dict(micro=(confidence > cutoff) & data['valid'], per_record=np.zeros_like(data['valid']))
    for i in range(len(p)):
        ids = np.flatnonzero(data['valid'][i])
        choice, _ = select_conditional(pi[i], q[i, ids])
        masks['per_record'][i, ids[choice]] = True
    groups = dict(all=np.ones(len(p), bool), signal=data['k'] > 0, noise=data['k'] == 0,
        middle=(data['snr'] >= -5) & (data['snr'] <= 5) & (data['k'] > 0),
        high=(data['snr'] >= 5) & (data['k'] > 0), low=(data['snr'] < -5) & (data['k'] > 0))
    report, all_rows = {}, {}
    for rule, selected in masks.items():
        rows = np.array([counts(params[mask], gt[:n]) for params, mask, gt, n in
                         zip(p, selected, data['truth'], data['k'])])
        all_rows[rule] = rows
        report[rule] = {g: summarize(rows[ix]) for g, ix in groups.items() if ix.any()}
        noise = groups['noise']
        report[rule]['noise']['p_nonempty'] = float((rows[noise, 1] > 0).mean())
    report.update(cutoff=cutoff, posterior_objective=objective, expected_truth=expected)
    return report, all_rows, masks, confidence


def evaluate(out, data_root, control_root):
    """Screen on the same validation split; no new confirmation claims."""
    data = dict(np.load(data_root/'validation_queries.npz'))
    record = torch.load(out/'residual.pth', map_location='cpu', weights_only=False)
    assert record['source_sha256'] == digest(__file__)
    assert record['parent_source_sha256'] == digest(conditional_set.__file__)
    assert record['feature_source_sha256'] == digest(Path(__file__).with_name('set_model.py'))
    assert record['validation_sha256'] == digest(data_root/'validation_queries.npz')
    model = ResidualSetDecoder().cuda()
    model.load_state_dict(record['model'])
    p, q, pi, loss = predict(model, batch_data(data))
    report, rows, masks, confidence = score_predictions(data, p, q, pi)
    np.savez_compressed(out/'validation_predictions.npz', parameters=p, quality=q, cardinality=pi,
        confidence=confidence, **{name+'_counts': value for name, value in rows.items()},
        **{name+'_selected': value for name, value in masks.items()})
    control = np.load(control_root/'validation_conditional_predictions.npz')
    reference, control_rows, _, _ = score_predictions(data, control['parameters'], control['quality'], control['cardinality'])
    dump(out/'validation_comparison.json', dict(status='complete', residual=report, raw_control=reference,
        epoch=record['epoch'], evaluated_loss=loss, validation_loss=record['validation_loss'],
        f1_difference={name: report[name]['signal']['f1']-reference[name]['signal']['f1'] for name in rows},
        scope='Validation screening, not independent confirmation; same training data, initialization and budget',
        source_sha256=digest(__file__), checkpoint_sha256=digest(out/'residual.pth'),
        data_sha256=digest(data_root/'validation_queries.npz'),
        control_predictions_sha256=digest(control_root/'validation_conditional_predictions.npz')))
    print(json.dumps(dict(epoch=record['epoch'], loss=loss, residual=report['micro'],
        raw_control=reference['micro']), indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--control-root', type=Path)
    ap.add_argument('--mode', choices=['verify', 'train', 'evaluate'], required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'verify':
        verify(a.out, a.data_root)
    elif a.mode == 'train':
        train(a.out, a.data_root)
    else:
        assert a.control_root is not None
        evaluate(a.out, a.data_root, a.control_root)


if __name__ == '__main__':
    main()
