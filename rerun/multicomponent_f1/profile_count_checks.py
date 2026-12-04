"""Preflight of matched count networks and differentiable profile feedback."""
import json
import os
import time
import numpy as np
import torch
from profile_count_model import ProfileCountNet
from count_branch_model import CountBranchNet
from localization_objective import objective
from frft_set_experiment import state_hash
from set_experiment import batch_data
from pilot import dump, digest


def verify(a, sources, protocol):
    core = json.loads((a.out/'core_verification.json').read_text())
    assert core['status'] == 'passed'
    assert core['core_sha256'] == sources['profiled_location.py']
    assert core['source_sha256'] == sources['profiled_location_checks.py']
    data = batch_data(dict(np.load(a.models/'train_queries.npz')))
    x, p, base, valid, truth, k = [v[:8] for v in data]
    torch.manual_seed(protocol['training']['initialization'])
    reference = CountBranchNet('conditional').cuda()
    archived = json.loads((a.bounded/'branches/initialization.json').read_text())
    assert state_hash(reference) == archived['full_state_sha256']
    reference_state = reference.state_dict()
    records = {}; initials = {}; initial_locations = {}
    for variant in protocol['variants']:
        torch.manual_seed(protocol['training']['initialization'])
        model = ProfileCountNet(variant).cuda()
        initials[variant] = state_hash(model)
        for name, value in reference_state.items():
            torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
        assert sum(v.numel() for v in model.parameters()) == 421561
        out = model(x, p, base, valid)
        initial_locations[variant] = out[-1][0].detach().clone()
        value = objective(out, None, truth, k)
        value.backward()
        assert torch.isfinite(value)
        assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        names = ['frft.orders', 'offset.3.weight', 'geometry_embedding.0.weight']
        names += ['profile_control.'+str(i)+'.bias' for i in range(4)]
        gradients = {name: float(dict(model.named_parameters())[name].grad.abs().max()) for name in names}
        assert all(v > 0 for v in gradients.values()), gradients
        mask = torch.arange(10, device='cuda')[None] < torch.arange(1, 11, device='cuda')[:, None]
        for points, quality, logits in out:
            assert torch.isfinite(points).all() and torch.isfinite(quality).all() and torch.isfinite(logits).all()
            assert torch.count_nonzero(quality[:, ~mask]) == 0
            assert torch.count_nonzero(quality[..., 0]) == 0
        # Compare a learnable damping/rate coordinate through the full forward
        # path. Saved output weights keep discrete assignments fixed locally.
        w = model.profile_control[-1].bias
        ix = int(w.grad.abs().argmax()); analytic = float(w.grad[ix]); original = float(w[ix]); values = []
        with torch.no_grad():
            for step in (-.002, .002):
                w[ix] = original+step
                values.append(float(objective(model(x, p, base, valid), None, truth, k)))
            w[ix] = original
        numeric = (values[1]-values[0])/.004
        np.testing.assert_allclose(analytic, numeric, atol=2e-4, rtol=.10)
        del out, value
        with torch.no_grad():
            # Nonzero offsets also exercise the post-offset scoring evidence.
            for layer in model.offset:
                layer.weight.normal_(0, .01)
            original_out = model(x, p, base, valid)[-1]
            scaled = model(x*2.3*np.exp(1.37j), p, base, valid)[-1]
            perm = torch.randperm(32, device='cuda')
            reordered = model(x, p[:, perm], base[:, perm], valid[:, perm])[-1]
            for u, v in zip(original_out, scaled):
                torch.testing.assert_close(u, v, atol=3e-4, rtol=3e-4)
            for u, v in zip(original_out, reordered):
                torch.testing.assert_close(u, v, atol=0, rtol=0)
            # Observe actual evidence calls, checking that every scoring refresh
            # is evaluated at the returned parameter state, rather than old p.
            evidence = model.evidence; observed = []
            def record_evidence(xx, pp, active, *args):
                observed.append(pp.detach().clone())
                return evidence(xx, pp, active, *args)
            model.evidence = record_evidence
            output = model(x, p, base, valid)
            assert len(observed) == 8
            for stage, (pp, _, _) in enumerate(output):
                torch.testing.assert_close(observed[2*stage+1], pp.reshape(-1,10,2), atol=0, rtol=0)
            del model.evidence
        del original_out, scaled, reordered, output, observed, evidence, record_evidence
        model.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); started = time.monotonic()
        xx, pp, bb, vv, tt, kk = [v[:64] for v in data]
        value = objective(model(xx, pp, bb, vv), None, tt, kk)
        value.backward(); torch.cuda.synchronize()
        assert torch.isfinite(value)
        assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        records[variant] = dict(gradients=gradients, finite_all_gradients=True,
            control_finite_difference=dict(index=ix, analytic=analytic, numeric=numeric),
            phase_scale_rank_permutation=True, score_evidence_at_updated_locations=True,
            padded_quality_zero=True, batch64_seconds=time.monotonic()-started,
            peak_memory_bytes=torch.cuda.max_memory_allocated())
        del model, value
    assert len(set(initials.values())) == 1
    difference = float((initial_locations['statistics']-initial_locations['feedback']).abs().max())
    assert difference > .001
    report = dict(status='passed', sources=sources, protocol=protocol, parameters=421561,
        core_receipt_sha256=digest(a.out/'core_verification.json'), identical_initial_state_sha256=initials['statistics'],
        inherited_initial_parameters_equal_archived=True, feedback_location_difference=difference,
        variants=records, data_sha256={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')},
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json', report)
    print(json.dumps(report), flush=True)
