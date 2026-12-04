"""Matched module subtraction: immutable preparation, CUDA qualification, one run/arm.

Only the original 4096/512 development data are opened. Baseline training is
reused, never repeated. Four-stage composite loss selects the earliest strict
minimum; two-stage five-field inference is a separate post-training artifact.
There is deliberately no regression scoring, calibration, or candidate choice.
"""
from pathlib import Path
import argparse
import hashlib
import math
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from rerun.f1_core_width_20261130 import run as previous
from rerun.f1_core_width_20261130 import evaluate as width_evaluator
from rerun.f1_core_stages_20261130 import evaluate as stage_evaluator
from rerun.f1_core_width_20261130.model import WidthCore
from rerun.core_module_deletions_20261201.model import (
    ModuleDeletionCore, VARIANTS, PARAMS, REMOVED_KEYS,
)

old = previous.old
sha, read, dump = old.sha, old.read, old.dump
save_npz, save_torch, state_copy = old.save_npz, old.save_torch, old.state_copy
state_hash, batch_data, objective = previous.state_hash, previous.batch_data, previous.objective
FIELDS = ('parameters', 'quality', 'cardinality', 'mu', 'expected')
OWN_FILES = ('protocol.json', 'model.py', 'test_model.py', 'train.py', 'test_train.py')
STAGE_FILES = ('protocol.json', 'evaluate.py', 'test_evaluate.py')
PREFLIGHT_FLAGS = (
    'initial_baseline_outputs_exact', 'all512_baseline_fourstage_outputs_exact',
    'all512_baseline_fourstage_loss_exact', 'all512_baseline_twostage_outputs_exact',
    'all_variants_physical_outputs_exact_on_sample', 'all40_batch_hashes_exact',
)


def protocol():
    p = read(HERE/'protocol.json')
    assert tuple(p['variants']) == VARIANTS and p['parameters'] == PARAMS
    assert tuple(p['new_training_variants']) == VARIANTS[1:]
    s = p['training']
    expected = dict(stages=4, inference_stages=2, epochs=40, batch_size=64,
                    updates=2560, batch_seed=741702, learning_rate=.0003,
                    minimum_learning_rate=.00003, weight_decay=.0001, gradient_clip=5)
    assert all(s[k] == value for k, value in expected.items())
    assert p['data']['train_records'] == 4096 and p['data']['validation_records'] == 512
    assert p['initial_parent']['variant'] == 'ff48' and p['initial_parent']['baseline_reused']
    return p


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def bound_path(rel):
    assert not Path(rel).is_absolute(), rel
    p = (ROOT/rel).resolve()
    p.relative_to(ROOT.resolve())
    return p


def verify(hashes):
    assert hashes
    for rel, digest in hashes.items():
        p = bound_path(rel)
        assert p.is_file() and sha(p) == digest, rel


def merge_hashes(dest, incoming):
    for rel, digest in incoming.items():
        assert rel not in dest or dest[rel] == digest, ('Binding changed', rel)
        dest[rel] = digest
    return dest


def bind_file(hashes, path, expected=None):
    digest = sha(path)
    assert expected is None or digest == expected, str(path)
    merge_hashes(hashes, {relative(path): digest})
    return digest


def source_hashes(parent):
    """Explicit immutable closure; unrelated future scorers are not swept in."""
    result = dict(read(Path(parent)/'prepared.json')['sources'])
    verify(result)
    for module in (width_evaluator.old, width_evaluator.controls, width_evaluator):
        bind_file(result, Path(module.__file__))
    for name in STAGE_FILES:
        bind_file(result, Path(stage_evaluator.__file__).with_name(name))
    for name in OWN_FILES:
        bind_file(result, HERE/name)
    return result


def strict_improvement(value, best):
    """Ties NEVER replace an earlier checkpoint; invalid losses are fatal."""
    if not math.isfinite(value) or math.isnan(best) or best == -math.inf:
        raise ValueError('Nonfinite validation loss')
    return value < best


def earliest_strict_minimum(values):
    best, selected = math.inf, None
    for epoch, value in enumerate(values, 1):
        if strict_improvement(value, best):
            best, selected = value, epoch
    if selected is None:
        raise ValueError('An empty history cannot select a checkpoint')
    return selected, best


def qualify_parent(parent):
    """Use the real width evaluator, not the controls/search qualifier by mistake."""
    parent = Path(parent).resolve()
    p = protocol()
    prep, checkpoint, identity = width_evaluator.qualify(parent, 'ff48')
    assert checkpoint.resolve() == (parent/'ff48/model.pth').resolve()
    assert sha(checkpoint) == identity['checkpoint_sha256'] == p['initial_parent']['checkpoint_sha256']
    folder = checkpoint.parent
    init, done = read(folder/'initialization.json'), read(folder/'done.json')
    initial_sha = bind_file({}, folder/'initial_state.pth', p['initial_parent']['initial_checkpoint_sha256'])
    assert init['initial_checkpoint_sha256'] == initial_sha
    assert init['state_sha256'] == p['initial_parent']['initial_state_sha256']
    audit = read(parent/'training_audit/ff48.json')
    assert audit['status'] == 'passed' and audit['parameters'] == PARAMS['baseline']
    assert audit['all_optimizer_step_counters'] == 2560
    assert audit['checkpoint_sha256'] == identity['checkpoint_sha256']
    assert audit['initial_state_sha256'] == init['state_sha256']
    history = read(folder/'history.json')
    assert len(history) == 40 and [r['epoch'] for r in history] == list(range(1, 41))
    assert [r['updates'] for r in history] == list(range(64, 2561, 64))
    assert [r['batch_sha256'] for r in history] == prep['history_batch_sha256']
    epoch, loss = earliest_strict_minimum([r['validation_loss'] for r in history])
    assert epoch == done['selected_epoch'] == audit['selected_epoch']
    assert loss == done['validation_loss']
    return prep, checkpoint, identity


def stage_binding(parent, width_id, data_sha):
    """Bind OLD stage-study validation only; never open its regression NPZs."""
    study = Path(parent).parent/'f1_core_stages_20261130'
    path = study/'validation/predictions.npz'
    sidecar = path.with_suffix('.json')
    meta = read(sidecar)
    done, replay = read(study/'evaluation/done.json'), read(study/'evaluation/replay.json')
    identity = meta['identity']
    assert done['status'] == 'complete' and replay['status'] == 'passed'
    assert replay['all27_exact'] and replay['done_sha256'] == sha(study/'evaluation/done.json')
    assert identity == done['identity'] == replay['identity']
    assert identity['checkpoint_sha256'] == width_id['checkpoint_sha256']
    assert identity['training_done_sha256'] == width_id['training_done_sha256']
    assert identity['checkpoint_path'] == width_id['checkpoint_path']
    assert meta['n'] == 512 and meta['input_sha256'] == data_sha
    assert meta['output_sha256'] == sha(path)
    assert meta['state_sha256_before'] == meta['state_sha256_after']
    assert set(meta['state_sha256_before']) == set(stage_evaluator.LEVELS)
    assert set(meta['state_sha256_before'].values()) == {done['actual_model']['state_sha256']}
    info = done['validation']
    assert info == replay['validation'] and info['n'] == 512
    assert info['sha256'] == sha(path) and info['sidecar_sha256'] == sha(sidecar)
    assert info['input_sha256'] == data_sha and info['path'] == 'validation/predictions.npz'
    assert done['prefix_equivalence']['all_exact'] and done['s4_width_cache_exact']
    assert done['levels'] == list(stage_evaluator.LEVELS)
    assert identity['protocol_sha256'] == sha(Path(stage_evaluator.__file__).with_name('protocol.json'))
    sources = dict(identity['sources'])
    verify(sources)
    for rel, digest in width_id['sources'].items():
        assert sources[rel] == digest, rel
    inputs = {}
    for item in (path, sidecar, study/'evaluation/done.json', study/'evaluation/replay.json'):
        bind_file(inputs, item)
    for name in ('done', 'replay'):
        item = Path(parent)/f'evaluation/ff48/{name}.json'
        bind_file(inputs, item, identity[f'width_evaluation_{name}_sha256'])
    return dict(path=relative(path), sidecar=relative(sidecar), sha256=sha(path),
                sidecar_sha256=sha(sidecar), sources=sources, inputs=inputs,
                state_sha256=done['actual_model']['state_sha256'])


def prepare(parent, out):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    relative(parent)
    relative(out)
    assert out != parent and not out.is_relative_to(parent)
    p = protocol()
    previous_prep, checkpoint, identity = qualify_parent(parent)
    inputs = dict(previous_prep['inputs'])
    verify(inputs)
    for name in ('prepared.json', 'preflight.json', 'training_audit/ff48.json', 'ff48/manifest.json'):
        bind_file(inputs, parent/name)
    manifest = read(parent/'ff48/manifest.json')['files']
    required = {'initial_state.pth', 'model.pth', 'final_state.pth', 'initialization.json',
                'done.json', 'history.json', 'validation_predictions.npz'}
    assert required <= set(manifest)
    for name, digest in manifest.items():
        assert Path(name).name == name
        bind_file(inputs, parent/'ff48'/name, digest)
    data = bound_path(previous_prep['data'])
    for split in ('train', 'validation'):
        bind_file(inputs, data/(split+'_queries.npz'), p['data'][split+'_queries_sha256'])
    stage = stage_binding(parent, identity, p['data']['validation_queries_sha256'])
    merge_hashes(inputs, stage['inputs'])
    sources = source_hashes(parent)
    merge_hashes(sources, identity['sources'])
    merge_hashes(sources, stage['sources'])
    verify(sources)
    record = dict(status='prepared', parent=relative(parent), data=previous_prep['data'],
                  sources=sources, inputs=inputs, protocol_sha256=sha(HERE/'protocol.json'),
                  parent_identity=identity, parent_checkpoint_sha256=sha(checkpoint),
                  parent_initial_checkpoint_sha256=p['initial_parent']['initial_checkpoint_sha256'],
                  parent_initial_state_sha256=p['initial_parent']['initial_state_sha256'],
                  stage_validation=stage, history_batch_sha256=previous_prep['history_batch_sha256'],
                  parameters=PARAMS, variants=list(VARIANTS), new_variants=list(VARIANTS[1:]),
                  training_stages=4, inference_stages=2, baseline_reused=True)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'prepared.json', record)
    print('CORE_MODULE_DELETIONS_PREPARED', flush=True)
    return record


def bindings(out, parent=None):
    prep = read(Path(out)/'prepared.json')
    p = protocol()
    assert prep['status'] == 'prepared' and prep['protocol_sha256'] == sha(HERE/'protocol.json')
    actual_parent = bound_path(prep['parent'])
    if parent is not None:
        assert Path(parent).resolve() == actual_parent, 'Parent differs from prepared binding'
    verify(prep['sources'])
    verify(prep['inputs'])
    expected = source_hashes(actual_parent)
    merge_hashes(expected, prep['parent_identity']['sources'])
    merge_hashes(expected, prep['stage_validation']['sources'])
    assert prep['sources'] == expected
    assert prep['parent_checkpoint_sha256'] == p['initial_parent']['checkpoint_sha256']
    assert prep['parent_initial_checkpoint_sha256'] == p['initial_parent']['initial_checkpoint_sha256']
    assert prep['parent_initial_state_sha256'] == p['initial_parent']['initial_state_sha256']
    assert prep['parameters'] == PARAMS and prep['variants'] == list(VARIANTS)
    assert prep['new_variants'] == list(VARIANTS[1:]) and prep['baseline_reused']
    assert prep['training_stages'] == 4 and prep['inference_stages'] == 2
    assert len(prep['history_batch_sha256']) == 40
    for split in ('train', 'validation'):
        rel = relative(bound_path(prep['data'])/(split+'_queries.npz'))
        assert prep['inputs'][rel] == p['data'][split+'_queries_sha256']
    return prep


def tensor_bytes(value):
    return value.detach().cpu().contiguous().numpy().tobytes()


def tensor_equal(actual, expected, name=''):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    assert tensor_bytes(actual) == tensor_bytes(expected), name


def tensor_audit(model):
    named = list(model.named_parameters(remove_duplicate=False))
    assert len(named) == len({id(value) for _, value in named}), 'Aliased parameters'
    assert len(named) == len({value.data_ptr() for _, value in named}), 'Aliased parameter storage'
    assert all(value.requires_grad and torch.isfinite(value).all() for _, value in named)
    state = model.state_dict()
    assert tuple(state) == tuple(name for name, _ in named), 'Unexpected persistent state'
    return {name: dict(shape=list(value.shape), dtype=str(value.dtype), numel=value.numel(),
                       sha256=hashlib.sha256(tensor_bytes(value)).hexdigest())
            for name, value in named}


def load_checkpoint(path, expected_sha):
    assert sha(path) == expected_sha, ('Checkpoint SHA mismatch', str(path))
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert isinstance(ck, dict) and ck.get('variant') == 'ff48' and isinstance(ck.get('model'), dict)
    return ck


def construct(variant, parent, device='cuda'):
    """Original untrained ff48 state ONLY; trained model is never an init source."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown module-deletion variant: {variant}')
    p = protocol()['initial_parent']
    checkpoint = Path(parent)/'ff48/initial_state.pth'
    ck = load_checkpoint(checkpoint, p['initial_checkpoint_sha256'])
    reference = WidthCore('ff48')
    reference.load_state_dict(ck['model'], strict=True)
    assert tuple(reference.state_dict()) == tuple(ck['model'])
    for name, value in reference.state_dict().items():
        tensor_equal(value, ck['model'][name], name)
    assert state_hash(reference) == p['initial_state_sha256']
    reference.stages = 4
    reference = reference.to(device)
    model = ModuleDeletionCore(variant, original=reference).to(device)
    model.stages = 4
    audit = tensor_audit(model)
    assert sum(row['numel'] for row in audit.values()) == PARAMS[variant]
    source = reference.state_dict()
    assert tuple(model.state_dict()) == tuple(name for name in source if name not in REMOVED_KEYS[variant])
    retained = {}
    for name, value in model.state_dict().items():
        tensor_equal(value, source[name], name)
        assert value.data_ptr() != source[name].data_ptr(), name
        retained[name] = hashlib.sha256(tensor_bytes(value)).hexdigest()
    assert state_hash(reference) == p['initial_state_sha256']
    assert int(model.training_guard_counts.sum()) == 0
    return model, reference, retained


def exact_arrays(actual, expected, fields=FIELDS, prefix=''):
    for name in fields:
        a, b = actual[name], expected[prefix+name]
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name


def load_data(prep, split):
    assert split in ('train', 'validation')
    p = protocol()
    path = bound_path(prep['data'])/(split+'_queries.npz')
    assert sha(path) == p['data'][split+'_queries_sha256']
    with np.load(path, allow_pickle=False) as z:
        raw = {name: z[name] for name in ('signals', 'initial', 'base', 'valid', 'truth', 'k')}
    n = p['data'][split+'_records']
    for name, shape in zip(raw, ((n, 128), (n, 32, 2), (n, 32, 3), (n, 32), (n, 10, 2), (n,))):
        assert raw[name].shape == shape and np.isfinite(raw[name]).all(), name
    assert raw['valid'].dtype == np.bool_ and raw['valid'].all()
    return batch_data(raw)


@torch.no_grad()
def evaluate_fourstage(model, data):
    model.stages = 4
    before = state_hash(model)
    result, loss = old.evaluate(model, data)
    assert set(result) == set(FIELDS[:3]) and math.isfinite(loss)
    assert state_hash(model) == before and model.stages == 4
    return result, loss


@torch.no_grad()
def evaluate_twostage(model, data):
    """Same original objective, but only s1/s2: diagnostic, NEVER selection."""
    before = state_hash(model)
    model.eval()
    model.stages = 2
    parts, total = [], 0.
    try:
        for first in range(0, len(data[0]), 16):
            x, p, b, v, t, k = [z[first:first+16] for z in data]
            outputs = model(x, p, b, v)
            assert len(outputs) == 2
            total += float(objective(outputs, None, t, k))*len(x)
            parts.append(stage_evaluator.stage_arrays(outputs, 2))
        result = {name: np.concatenate([r[name] for r in parts]) for name in FIELDS}
        width_evaluator.validate_outputs(result, len(data[0]))
        loss = total/len(data[0])
        assert math.isfinite(loss) and state_hash(model) == before
        return result, loss
    finally:
        model.stages = 4


def gradient_audit(model):
    report = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        assert grad is not None and torch.isfinite(grad).all(), name
        report[name] = dict(non_none=True, finite=True, nonzero=int(torch.count_nonzero(grad)),
                            sha256=hashlib.sha256(tensor_bytes(grad)).hexdigest())
    assert report
    return report


def permutation_hashes(device='cuda'):
    generator = torch.Generator(device=device).manual_seed(protocol()['training']['batch_seed'])
    return [hashlib.sha256(tensor_bytes(torch.randperm(4096, device=device, generator=generator))).hexdigest()
            for _ in range(40)]


def check(out, parent=None):
    out = Path(out)
    if (out/'preflight.json').exists():
        raise FileExistsError(out/'preflight.json')
    prep = bindings(out, parent)
    parent = bound_path(prep['parent'])
    prepared_sha = sha(out/'prepared.json')
    runtime = old.configure_cuda()
    old.same_runtime(runtime, read(parent/'preflight.json')['runtime'])
    validation = load_data(prep, 'validation')
    assert len(validation[0]) == 512
    args = [value[:8] for value in validation]
    baseline, reference, _ = construct('baseline', parent)
    baseline.stages = reference.stages = 4
    baseline.eval()
    reference.eval()
    with torch.no_grad():
        original, actual = reference(*args[:4]), baseline(*args[:4])
        assert len(original) == len(actual) == 4
        for stage, (aa, bb) in enumerate(zip(original, actual), 1):
            for index, (a, b) in enumerate(zip(aa, bb)):
                tensor_equal(a, b, f'initial stage {stage} field {index}')
        assert float(objective(original, None, args[4], args[5])) == float(objective(actual, None, args[4], args[5]))
    checks = {}
    for variant in VARIANTS:
        model, _, retained = construct(variant, parent)
        before = state_hash(model)
        model.train()
        output = model(*args[:4])
        assert len(output) == 4
        physics = []
        for aa, bb in zip(original, output):
            tensor_equal(aa[0], bb[0], variant)
            physics.append(hashlib.sha256(tensor_bytes(bb[0])).hexdigest())
        loss = objective(output, None, args[4], args[5])
        assert torch.isfinite(loss)
        loss.backward()
        gradients = gradient_audit(model)
        audit = tensor_audit(model)
        assert state_hash(model) == before and int(model.training_guard_counts.sum()) == 8*10*4
        checks[variant] = dict(initial_state_sha256=before, retained=retained,
                               tensors=audit, parameters=PARAMS[variant], parameter_tensors=len(audit),
                               removed_keys=list(REMOVED_KEYS[variant]), gradients=gradients,
                               all_gradients_finite=True, all_gradients_non_none=True,
                               zero_gradients_allowed=True, unique_parameters=True,
                               all4_stage_positions_exact=True, stage_position_sha256=physics,
                               sample_loss=float(loss.detach()), guard_choices=model.training_guard_counts.cpu().tolist())
        del model
    ck = load_checkpoint(parent/'ff48/model.pth', prep['parent_checkpoint_sha256'])
    baseline.load_state_dict(ck['model'], strict=True)
    reference.load_state_dict(ck['model'], strict=True)
    baseline.stages = reference.stages = 4
    pred4, loss4 = evaluate_fourstage(baseline, validation)
    original4, reference_loss = evaluate_fourstage(reference, validation)
    exact_arrays(pred4, original4, FIELDS[:3])
    with np.load(parent/'ff48/validation_predictions.npz', allow_pickle=False) as z:
        assert set(z.files) == set(FIELDS[:3])
        exact_arrays(pred4, z, FIELDS[:3])
    assert loss4 == reference_loss == ck['validation_loss'] == read(parent/'ff48/done.json')['validation_loss']
    pred2, loss2 = evaluate_twostage(baseline, validation)
    again2, again_loss = evaluate_twostage(baseline, validation)
    exact_arrays(pred2, again2)
    assert loss2 == again_loss
    with np.load(bound_path(prep['stage_validation']['path']), allow_pickle=False) as z:
        exact_arrays(pred2, z, prefix='s2|')
        exact_arrays(pred4, z, FIELDS[:3], prefix='s4|')
    assert state_hash(baseline) == prep['stage_validation']['state_sha256']
    hashes = permutation_hashes()
    assert hashes == prep['history_batch_sha256']
    assert bindings(out, parent) == prep and sha(out/'prepared.json') == prepared_sha
    report = dict(status='passed', prepared_sha256=prepared_sha, sources=prep['sources'],
                  inputs=prep['inputs'], runtime=runtime, variants=checks, initial_sample_n=8,
                  history_batch_sha256=hashes, optimizer_steps=0, training_stages=4,
                  inference_stages=2, baseline_reused=True, baseline_fourstage_validation_loss=loss4,
                  baseline_twostage_diagnostic_loss=loss2,
                  baseline_twostage_loss_used_for_selection=False,
                  **{name: True for name in PREFLIGHT_FLAGS})
    dump(out/'preflight.json', report)
    print('CORE_MODULE_DELETIONS_PREFLIGHT_PASS', flush=True)
    return report


def require_preflight(out, prep):
    path = Path(out)/'preflight.json'
    if not path.is_file():
        raise FileNotFoundError('Full CUDA preflight required before training: '+str(path))
    pf = read(path)
    assert pf['status'] == 'passed' and pf['prepared_sha256'] == sha(Path(out)/'prepared.json')
    assert pf['sources'] == prep['sources'] and pf['inputs'] == prep['inputs']
    assert all(pf[name] is True for name in PREFLIGHT_FLAGS)
    assert pf['optimizer_steps'] == 0 and pf['initial_sample_n'] == 8
    assert pf['training_stages'] == 4 and pf['inference_stages'] == 2 and pf['baseline_reused']
    assert pf['history_batch_sha256'] == prep['history_batch_sha256']
    assert set(pf['variants']) == set(VARIANTS)
    assert pf['variants']['baseline']['initial_state_sha256'] == prep['parent_initial_state_sha256']
    baseline_physics = pf['variants']['baseline']['stage_position_sha256']
    for variant in VARIANTS:
        row = pf['variants'][variant]
        assert row['parameters'] == PARAMS[variant]
        assert all(row[key] is True for key in ('all_gradients_finite', 'all_gradients_non_none',
                                               'unique_parameters', 'all4_stage_positions_exact'))
        assert row['removed_keys'] == list(REMOVED_KEYS[variant])
        assert row['initial_state_sha256'] and row['retained']
        assert row['parameter_tensors'] == len(row['tensors']) == len(row['retained'])
        assert set(row['gradients']) == set(row['retained']) == set(row['tensors'])
        assert sum(item['numel'] for item in row['tensors'].values()) == PARAMS[variant]
        assert all(item['non_none'] is True and item['finite'] is True for item in row['gradients'].values())
        assert all(row['tensors'][name]['sha256'] == digest for name, digest in row['retained'].items())
        assert len(row['stage_position_sha256']) == 4 and row['stage_position_sha256'] == baseline_physics
    return pf


def make_optimizer(model, settings):
    """Keep original group order AND the empty learned-order group."""
    optimizer = torch.optim.AdamW([
        dict(params=list(model.parameters()), lr=settings['learning_rate'], weight_decay=settings['weight_decay']),
        dict(params=[], lr=.0001, weight_decay=0),
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings['epochs'], eta_min=settings['minimum_learning_rate'])
    return optimizer, scheduler


def train(out, variant, parent=None):
    if variant not in VARIANTS[1:]:
        raise ValueError('Train exactly one new deletion variant; baseline is reused')
    out = Path(out)
    if not (out/'preflight.json').is_file():
        raise FileNotFoundError('Full CUDA preflight required before training')
    if (out/variant).exists():
        raise FileExistsError(out/variant)
    prep = bindings(out, parent)
    pf = require_preflight(out, prep)
    parent = bound_path(prep['parent'])
    prepared_sha, preflight_sha = sha(out/'prepared.json'), sha(out/'preflight.json')
    runtime = old.configure_cuda()
    old.same_runtime(runtime, pf['runtime'])
    old.same_runtime(runtime, read(parent/'preflight.json')['runtime'])
    folder = out/variant
    folder.mkdir(exist_ok=False)  # A partial run is NOT permission to resume/rerun.
    training, validation = load_data(prep, 'train'), load_data(prep, 'validation')
    model, reference, retained = construct(variant, parent)
    del reference
    assert state_hash(model) == pf['variants'][variant]['initial_state_sha256']
    assert retained == pf['variants'][variant]['retained']
    assert tensor_audit(model) == pf['variants'][variant]['tensors']
    settings = protocol()['training']
    save_torch(folder/'initial_state.pth', dict(model=state_copy(model), variant=variant))
    init = dict(variant=variant, parameters=PARAMS[variant], state_sha256=state_hash(model),
                initial_checkpoint_sha256=sha(folder/'initial_state.pth'), retained=retained,
                tensors=tensor_audit(model), removed_keys=list(REMOVED_KEYS[variant]), settings=settings,
                sources=prep['sources'], inputs=prep['inputs'], prepared_sha256=prepared_sha,
                preflight_sha256=preflight_sha, parent_initial_checkpoint_sha256=prep['parent_initial_checkpoint_sha256'],
                runtime=runtime, training_stages=4, inference_stages=2)
    dump(folder/'initialization.json', init)
    optimizer, scheduler = make_optimizer(model, settings)
    generator = torch.Generator(device='cuda').manual_seed(settings['batch_seed'])
    history, best, selected_state, selected_epoch, updates = [], math.inf, None, None, 0
    started = time.monotonic()
    for epoch in range(40):
        # No changing exposed code or input evidence while a run is active.
        verify(prep['sources'])
        assert sha(out/'prepared.json') == prepared_sha and sha(out/'preflight.json') == preflight_sha
        model.stages = 4
        model.train()
        total = 0.
        order = torch.randperm(4096, device='cuda', generator=generator)
        batch_sha = hashlib.sha256(tensor_bytes(order)).hexdigest()
        assert batch_sha == prep['history_batch_sha256'][epoch]
        rates = [group['lr'] for group in optimizer.param_groups]
        for index in order.split(64):
            x, p, b, v, t, k = [z[index] for z in training]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x, p, b, v)
            assert len(outputs) == 4
            loss = objective(outputs, None, t, k)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip'])
            assert torch.isfinite(loss) and torch.isfinite(norm)
            assert all(parameter.grad is not None for parameter in model.parameters())
            optimizer.step()
            updates += 1
            total += float(loss.detach())*len(index)
        scheduler.step()
        _, value = evaluate_fourstage(model, validation)
        row = dict(epoch=epoch+1, train_loss=total/4096, validation_loss=value,
                   validation_loss_stages=4, batch_sha256=batch_sha, updates=updates,
                   learning_rates=rates, seconds=time.monotonic()-started)
        history.append(row)
        dump(folder/('epoch_%02d.json' % (epoch+1)), row)
        print('CORE_MODULE_DELETIONS_EPOCH', variant, row, flush=True)
        if strict_improvement(value, best):
            best, selected_epoch, selected_state = value, epoch+1, state_copy(model)
    assert updates == 2560 and len(history) == 40
    assert (selected_epoch, best) == earliest_strict_minimum([r['validation_loss'] for r in history])
    assert int(model.training_guard_counts.sum()) == 4096*40*10*4
    assert len(optimizer.state) == len(list(model.parameters()))
    steps = [int(value['step']) for value in optimizer.state.values()]
    assert steps and set(steps) == {2560}
    final_hash = state_hash(model)
    guard_choices = model.training_guard_counts.cpu().tolist()
    save_torch(folder/'final_state.pth', dict(
        model=state_copy(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        batch_rng=generator.get_state(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
        epoch=40, updates=2560, initialization=init, training_stages=4, guard_choices=guard_choices))
    save_torch(folder/'model.pth', dict(
        model=selected_state, variant=variant, epoch=selected_epoch, validation_loss=best,
        validation_loss_stages=4, selection_rule='earliest_strict_minimum_fourstage_composite',
        initialization=init, sources=prep['sources'], training_stages=4, inference_stages=2))
    model.load_state_dict(selected_state, strict=True)
    selected_hash = state_hash(model)
    pred4, loss4 = evaluate_fourstage(model, validation)
    again4, loss4_again = evaluate_fourstage(model, validation)
    assert loss4 == loss4_again == best
    exact_arrays(pred4, again4, FIELDS[:3])
    with np.load(parent/'ff48/validation_predictions.npz', allow_pickle=False) as z:
        exact_arrays(pred4, z, ('parameters',))
    pred2, loss2 = evaluate_twostage(model, validation)
    again2, loss2_again = evaluate_twostage(model, validation)
    exact_arrays(pred2, again2)
    assert loss2 == loss2_again
    with np.load(bound_path(prep['stage_validation']['path']), allow_pickle=False) as z:
        exact_arrays(pred2, z, ('parameters',), prefix='s2|')
    assert model.stages == 4 and state_hash(model) == selected_hash
    save_npz(folder/'fourstage_validation_predictions.npz', **pred4)
    save_npz(folder/'validation_predictions.npz', **pred2)
    dump(folder/'history.json', history)
    dump(folder/'tensor_audit.json', dict(
        parameters=PARAMS[variant], parameter_tensors=len(retained), removed_keys=list(REMOVED_KEYS[variant]),
        initial_state_sha256=init['state_sha256'], selected_state_sha256=selected_hash,
        final_state_sha256=final_hash, selected_tensors=tensor_audit(model),
        optimizer_parameter_names=list(retained), optimizer_step_counters=steps,
        optimizer_group_sizes=[len(group['params']) for group in optimizer.param_groups],
        surviving_initial_tensors_parent_byte_exact=True, selected_state_unchanged_after_replay=True))
    assert bindings(out, parent) == prep and require_preflight(out, prep) == pf
    assert sha(out/'prepared.json') == prepared_sha and sha(out/'preflight.json') == preflight_sha
    done = dict(status='complete', variant=variant, selected_epoch=selected_epoch, epoch=40,
                updates=2560, parameters=PARAMS[variant], training_stages=4, inference_stages=2,
                validation_loss=best, validation_loss_stages=4,
                selected_fourstage_validation_loss=loss4, twostage_validation_loss=loss2,
                twostage_loss_is_diagnostic_only=True,
                selection_rule='earliest_strict_minimum_fourstage_composite_not_F1',
                inference_prediction_fields=list(FIELDS), fourstage_prediction_fields=list(FIELDS[:3]),
                all512_selected_outputs_replayed=True, all512_selected_fourstage_outputs_replayed=True,
                all512_selected_twostage_outputs_replayed=True,
                all512_fourstage_parameters_parent_exact=True, all512_twostage_parameters_parent_exact=True,
                checkpoint_sha256=sha(folder/'model.pth'), initial_state_sha256=init['state_sha256'],
                selected_state_sha256=selected_hash, final_state_sha256=final_hash,
                guard_choices=guard_choices, sources=prep['sources'], runtime=runtime,
                prepared_sha256=prepared_sha, preflight_sha256=preflight_sha,
                regression_scored=False, candidate_selected=False, seconds=time.monotonic()-started)
    dump(folder/'done.json', done)
    dump(folder/'manifest.json', dict(files={p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))
    print('CORE_MODULE_DELETIONS_TRAINING_COMPLETE', variant, flush=True)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'check', 'train'), required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS)
    args = parser.parse_args(argv)
    if args.mode != 'train' and args.variant is not None:
        parser.error('--variant is only valid for train; check qualifies every variant')
    if args.mode == 'train' and args.variant not in VARIANTS[1:]:
        parser.error('train requires one new --variant; baseline is reused')
    if args.mode == 'prepare':
        return prepare(args.parent, args.out)
    if args.mode == 'check':
        return check(args.out, args.parent)
    return train(args.out, args.variant, args.parent)


if __name__ == '__main__':
    main()
