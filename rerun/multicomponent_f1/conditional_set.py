"""Continuous set output with explicit count and conditional match probabilities.

This mechanism pilot addresses the independent-slot cardinality assumption.
All choices are frozen before a new confirmation set is generated.
"""
from pathlib import Path
import argparse
import itertools
import json
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from pilot import dump, digest, counts, summarize
from set_model import ContinuousSetDecoder, signal_features
from set_experiment import batch_data


class ConditionalSetDecoder(ContinuousSetDecoder):
    def __init__(self):
        super().__init__(move=True)
        del self.existence
        self.quality = nn.ModuleList([nn.Linear(96, 33) for _ in range(self.stages)])
        self.cardinality = nn.ModuleList([nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96),
            nn.GELU(), nn.Linear(96, 33)) for _ in range(self.stages)])
        for layer in self.quality:
            nn.init.constant_(layer.bias, -2.)

    def forward(self, signal, initial, base, valid):
        p = initial.clone()
        hidden = self.base(base)*valid[..., None]
        outputs = []
        for stage in range(self.stages):
            wave, gram = signal_features(signal, p, valid)
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave), pair, valid)
            p = (p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.]))
            p = p.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
            pooled = torch.cat(((hidden*valid[..., None]).sum(1)/valid.sum(1, keepdim=True).clamp_min(1),
                hidden.masked_fill(~valid[..., None], -1e4).amax(1)), -1)
            count_logits = self.cardinality[stage](pooled)
            q = self.quality[stage](hidden).sigmoid()*valid[..., None]
            # Train raw conditional marginals with a proper Bernoulli loss.
            # A hard sum-to-k projection in this loss can prevent all-negative
            # queries from decreasing together. Apply the feasibility cap only
            # in the decision rule; K=0 has exactly zero matched probability.
            q = q*(torch.arange(33, device=q.device)[None, None, :] > 0)
            outputs.append((p, q, count_logits))
        return outputs


def conditional_loss(outputs, valid, truth, k):
    losses = []
    for p, q, cardinality in outputs:
        selected_q = q.gather(-1, k[:, None, None].expand(-1, q.shape[1], 1))[..., 0]
        posterior_quality = (q*cardinality.softmax(-1)[:, None, :]).sum(-1)
        labels = torch.zeros_like(selected_q)
        predicted, target = [], []
        cost = ((p.detach()[:, :, None]-truth[:, None]).abs()/p.new_tensor([1., 4.])).sum(-1).cpu().numpy()
        score, mask = posterior_quality.detach().cpu().numpy(), valid.cpu().numpy()
        for i, number in enumerate(k.cpu().tolist()):
            if not number:
                continue
            ids = np.flatnonzero(mask[i])
            row, col = linear_sum_assignment(cost[i, ids, :number]-.5*score[i, ids, None])
            row = ids[row]
            error = (p[i, row]-truth[i, col])/p.new_tensor([64., 256.])
            labels[i, row] = (error.detach().norm(dim=-1) < .05).to(labels.dtype)
            predicted.append(p[i, row])
            target.append(truth[i, col])
        bce = (F.binary_cross_entropy(selected_q.clamp(1e-7, 1-1e-7), labels, reduction='none')*valid).sum()/valid.sum().clamp_min(1)
        count_nll = F.cross_entropy(cardinality, k)
        loc = p.sum()*0
        if predicted:
            error = (torch.cat(predicted)-torch.cat(target))/p.new_tensor([1., 4.])
            loc = F.smooth_l1_loss(error, torch.zeros_like(error))
        losses.append(2*bce+.2*count_nll+.25*loc)
    return torch.stack(losses).mean()


def project_quality(quality):
    quality = np.asarray(quality, float)
    k = np.arange(quality.shape[1])
    return quality*np.minimum(1., k/np.maximum(quality.sum(0), 1e-12))[None, :]


def select_conditional(pi, quality):
    """Bayes F1 under fixed distinct-slot associations, no slot independence.

q_ik=P(slot i is correctly localized | K=k,x). Full-query training associations
approximate the subset-dependent matching used by the final metric.
"""
    pi, quality = np.asarray(pi, float), project_quality(quality)
    n = len(quality)
    if not n:
        return np.array([], int), np.array([pi[0]])
    cardinality = np.arange(quality.shape[1])
    m = np.arange(1, n+1)
    contributions = (2*quality*pi[None, :]) @ (1/(cardinality[:, None]+m[None, :]))
    choices = [np.array([], int)]+[np.argsort(-contributions[:, j])[:j+1] for j in range(n)]
    utility = np.r_[pi[0], [contributions[choices[j+1], j].sum() for j in range(n)]]
    return choices[int(utility.argmax())], utility


@torch.no_grad()
def predict(model, data):
    model.eval()
    ps, qs, pis = [], [], []
    loss = 0.
    for start in range(0, len(data[0]), 64):
        x, p, base, valid, truth, k = [value[start:start+64] for value in data]
        output = model(x, p, base, valid)
        loss += float(conditional_loss(output, valid, truth, k))*len(x)
        ps.append(output[-1][0].cpu().numpy())
        qs.append(output[-1][1].cpu().numpy())
        pis.append(output[-1][2].softmax(-1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(qs), np.concatenate(pis), loss/len(data[0])


def train(out, data_root):
    training, validation = [dict(np.load(data_root/(split+'_queries.npz'))) for split in ('train', 'validation')]
    ts, vs = batch_data(training), batch_data(validation)
    torch.manual_seed(741306)
    model = ConditionalSetDecoder().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=3e-5)
    generator = torch.Generator(device='cuda').manual_seed(741307)
    started, history, best = time.monotonic(), [], float('inf')
    for epoch in range(40):
        model.train()
        total = 0.
        for ix in torch.randperm(len(training['k']), device='cuda', generator=generator).split(64):
            x, p, base, valid, truth, k = [value[ix] for value in ts]
            output = model(x, p, base, valid)
            loss = conditional_loss(output, valid, truth, k)
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            optimizer.step()
            total += float(loss)*len(ix)
        schedule.step()
        _, _, _, vl = predict(model, vs)
        row = dict(epoch=epoch+1, train_loss=total/len(training['k']), validation_loss=vl,
                   seconds=time.monotonic()-started)
        history.append(row)
        dump(out/'conditional_history.json', history)
        print(json.dumps(row), flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, validation_loss=vl,
                source_sha256=digest(__file__), shared_source_sha256=digest(Path(__file__).with_name('set_model.py')),
                train_sha256=digest(data_root/'train_queries.npz'), validation_sha256=digest(data_root/'validation_queries.npz')),
                out/'conditional.pth')
    dump(out/'conditional_done.json', dict(status='complete', seconds=time.monotonic()-started,
        best_validation_loss=best, parameters=sum(p.numel() for p in model.parameters()), gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def evaluate(out, data_root, split):
    data = dict(np.load(data_root/(split+'_queries.npz')))
    record = torch.load(out/'conditional.pth', map_location='cpu', weights_only=False)
    assert record['source_sha256'] == digest(__file__)
    assert record['shared_source_sha256'] == digest(Path(__file__).with_name('set_model.py'))
    model = ConditionalSetDecoder().cuda()
    model.load_state_dict(record['model'])
    p, q, pi, loss = predict(model, batch_data(data))
    rows, selected = [], np.zeros_like(data['valid'])
    for i, (params, quality, probability, valid, truth, k) in enumerate(zip(p, q, pi, data['valid'], data['truth'], data['k'])):
        ids = np.flatnonzero(valid)
        choice, _ = select_conditional(probability, quality[ids])
        choice = ids[choice]
        selected[i, choice] = True
        rows.append(counts(params[choice], truth[:k]))
    rows = np.array(rows)
    report = {}
    group_values = dict(signal_present=data['k'] > 0, noise=data['k'] == 0,
                        **{str(g): data['groups'] == g for g in np.unique(data['groups'])})
    for group, mask in group_values.items():
        if not mask.any():
            continue
        report[group] = summarize(rows[mask])
        if group == 'noise':
            report[group].update(p_nonempty=float((rows[mask, 1] > 0).mean()),
                                fp_per_signal=float(rows[mask, 1].mean()), mean_p_empty=float(pi[mask, 0].mean()))
    np.savez_compressed(out/(split+'_conditional_predictions.npz'), parameters=p, quality=q,
                        cardinality=pi, selected=selected, counts=rows)
    dump(out/(split+'_conditional_summary.json'), dict(status='complete', groups=report, epoch=record['epoch'],
        validation_loss=record['validation_loss'], evaluated_loss=loss, source_sha256=digest(__file__),
        data_sha256=digest(data_root/(split+'_queries.npz'))))
    print(json.dumps({g: v for g, v in report.items() if g in ('signal_present', 'mixed', 'noise')}, indent=2), flush=True)


def verify(out, data_root):
    # Correlated cardinality posterior: half empty, half uniformly random pairs.
    states = np.array(list(itertools.product([0, 1], repeat=3)))
    weights = np.where(states.sum(1) == 0, .5, np.where(states.sum(1) == 2, 1/6, 0.))
    pi, q = np.zeros(4), np.zeros((3, 4))
    for s, w in zip(states, weights):
        pi[s.sum()] += w
        q[:, s.sum()] += w*s
    q = q/np.maximum(pi[None, :], 1e-12)
    choice, utility = select_conditional(pi, q)
    exact = np.full(4, -np.inf)
    for action in states:
        value = 0.
        for s, w in zip(states, weights):
            denom = int(action.sum()+s.sum())
            value += w*(2*(action*s).sum()/denom if denom else 1.)
        exact[action.sum()] = max(exact[action.sum()], value)
    np.testing.assert_allclose(utility, exact, atol=1e-12)
    assert len(choice) == 0
    data = dict(np.load(data_root/'validation_queries.npz'))
    ts = [x[:4] for x in batch_data(data)]
    torch.manual_seed(741306)
    model = ConditionalSetDecoder().cuda()
    x, p, base, valid, truth, k = ts
    output = model(x, p, base, valid)
    loss = conditional_loss(output, valid, truth, k)
    loss.backward()
    gradients = [z.grad for z in model.parameters() if z.grad is not None]
    assert gradients and all(torch.isfinite(z).all() for z in gradients)
    assert float(model.offset[-1].weight.grad.abs().max()) > 0
    model.eval()
    with torch.no_grad():
        original = model(x, p, base, valid)[-1]
        shifted = model(x*2.3*np.exp(1.37j), p, base, valid)[-1]
        permutation = torch.randperm(p.shape[1], device='cuda')
        permuted = model(x, p[:, permutation], base[:, permutation], valid[:, permutation])[-1]
    for first, second in zip(original, shifted):
        torch.testing.assert_close(first, second, atol=2e-5, rtol=2e-5)
    for i in range(2):
        torch.testing.assert_close(original[i][:, permutation], permuted[i], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(original[2], permuted[2], atol=2e-5, rtol=2e-5)
    for quality in original[1].cpu().numpy():
        assert np.all(project_quality(quality).sum(0) <= np.arange(33)+1e-8)
    model.zero_grad()
    impossible = torch.full_like(truth, 1000.)
    q_loss = conditional_loss(model(x, p, base, valid), valid, impossible, torch.full_like(k, 3))
    q_loss.backward()
    all_negative_gradient = float(model.quality[-1].bias.grad[3])
    assert all_negative_gradient > 1e-3, all_negative_gradient
    dump(out/'conditional_verification.json', dict(status='passed', finite_gradients=True,
        scale_phase_invariance=True, permutation_equivariance=True, conditional_cardinality_capacity=True,
        all_negative_quality_bias_gradient=all_negative_gradient,
        correlated_posterior_enumeration_error=float(abs(utility-exact).max()), source_sha256=digest(__file__)))
    print('CONDITIONAL_SET_VERIFIED', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--mode', choices=['train', 'verify', 'evaluate'], required=True)
    ap.add_argument('--split', choices=['validation', 'test'], default='test')
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'train':
        train(a.out, a.data_root)
    elif a.mode == 'verify':
        verify(a.out, a.data_root)
    else:
        evaluate(a.out, a.data_root, a.split)


if __name__ == '__main__':
    main()
