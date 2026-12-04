"""Independent saved-array audit: NumPy/SciPy only; never imports a producer/model.
Primary deployment choices are persisted before ANY labels. The separately named
legacy development screen uses the old 42 H0 labels, then persists its supplemental
choices before truth coordinates. Neither rule selects/promotes an architecture.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, time
import numpy as np
from scipy.optimize import brentq, linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = ('no_base', 'no_wave', 'no_context', 'no_condition', 'no_geometry',
            'no_value_out', 'no_ff', 'no_refresh', 'reset_hidden')
PARAMETERS = dict(zip(('baseline', *VARIANTS), (66022, 65446, 61510, 65254, 56326, 64966, 47206, 56470, 66022, 66022)))
FIELDS = ('parameters', 'quality', 'cardinality', 'mu', 'expected')
RATIO, BOOTSTRAPS, SEED = .7797064578041168, 2000, 746901
GROUPS = {'calibration_noise': 4096, 'test_noise': 4096, 'mixed': 1000, 'froc': 500,
          **{'snr%+d' % s: 500 for s in range(-15, 31, 5)},
          **{'count%d' % k: 500 for k in range(2, 11)},
          **{'amplitude%.1f' % a: 1000 for a in (.1, .3, .5, .7)}}
SCOPE = 'Matched single-block deletion; training4/inference2; reused development/regression, NOT new confirmation.'
ABSENCE = dict(selected=None, selected_variant=None, cumulative_variant=None, automatic_promotion=False,
               ranking_gate=False, hidden_loss_tolerance=None, independent_confirmation=False)


def require(condition, message):
    if not condition: raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as stream: json.dump(value, stream, indent=2, allow_nan=False)


def save(path, arrays):
    with Path(path).open('xb') as stream: np.savez_compressed(stream, **arrays)


def stamp():
    return dict(utc=datetime.now(timezone.utc).isoformat(), unix_ns=time.time_ns())


class Bindings:
    """Hash each input at first use and again at completion; never deserialize weights."""
    def __init__(self, root=ROOT): self.root, self.files = Path(root), {}
    def resolve(self, name):
        path = Path(name)
        require('..' not in path.parts, 'Binding traversal')
        path = (path if path.is_absolute() else self.root/path).resolve()
        require(not any(s in str(path) for s in ('907211', 'f1_core_confirmation_20261201')), 'Forbidden confirmation')
        return path
    def bind(self, path, expected=None):
        path = self.resolve(path); key = str(path)
        value = self.files[key] if key in self.files else sha(path)
        require(expected is None or value == expected, 'Hash mismatch: '+key)
        self.files[key] = value
        return value
    def verify(self, mapping):
        require(bool(mapping), 'Empty binding map')
        for path, value in mapping.items(): self.bind(path, value)
    def json(self, path):
        path = self.resolve(path); self.bind(path)
        return json.loads(path.read_text(encoding='utf-8'))
    def npz(self, path, keys=None):
        path = self.resolve(path); self.bind(path)
        with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in (z.files if keys is None else keys)}
    def finish(self):
        for path, value in self.files.items(): require(sha(path) == value, 'Binding changed at end: '+path)


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), 'Arrays not byte identical')


def exact_counts(actual, archived):
    require(archived.ndim == 2 and archived.shape[1] in (3, 5), 'Archived count columns')
    exact(actual, archived[:, :3])  # Legacy last two columns are not metrics here.


def moments(quality, cardinality):
    q, pi = np.asarray(quality, np.float64), np.asarray(cardinality, np.float64)
    require(pi.ndim == 2 and pi.shape[1] == 11 and q.shape == (len(pi), 10, 10, 11), 'Moment shapes')
    require(np.isfinite(q).all() and np.isfinite(pi).all() and ((q >= 0) & (q <= 1)).all()
            and ((pi >= 0) & (pi <= 1)).all() and np.allclose(pi.sum(-1), 1., rtol=0, atol=1e-6), 'Probabilities')
    k = np.arange(11)
    capped = q*np.minimum(1., k[None, None, None, :]/np.maximum(q.sum(2, keepdims=True), 1e-12))
    return (capped*pi[:, None, None, :]).sum((2, 3)), (pi*k).sum(-1)


def predictions(z, n):
    require(set(z) == set(FIELDS), 'Exactly five prediction fields')
    for f, shape in zip(FIELDS, ((n, 10, 10, 2), (n, 10, 10, 11), (n, 11), (n, 10), (n,))):
        require(z[f].shape == shape and np.isfinite(z[f]).all()
                and z[f].dtype == (np.float32 if f in FIELDS[:3] else np.float64), 'Prediction '+f)
    active = np.arange(10)[None, :] < np.arange(1, 11)[:, None]
    require((np.abs(z['parameters']) <= [32., 68.]).all() and (z['quality'][:, ~active] == 0).all()
            and (z['quality'][..., 0] == 0).all(), 'Bounds/inactive quality')
    mu, expected = moments(z['quality'], z['cardinality'])
    exact(mu, z['mu']); exact(expected, z['expected'])
    return z


def load_prediction(path, n, b, baseline=False):
    z = b.npz(path, ['s2|'+f for f in FIELDS] if baseline else None)
    return predictions({f: z['s2|'+f] for f in FIELDS} if baseline else z, n)


def decide(mu, ratio=RATIO, cutoff=0.):
    mu = np.asarray(mu, float)
    require(mu.ndim == 2 and mu.shape[1] == 10 and np.isfinite(mu).all()
            and np.isfinite(ratio) and np.isfinite(cutoff), 'Decision inputs')
    utility = 2*mu-ratio*np.arange(1, 11); scores = utility.max(1)
    return np.where(scores > cutoff, utility.argmax(1)+1, 0), scores


def development_ratio(mu, expected):
    require(np.asarray(mu).shape == (len(expected), 10) and np.isfinite(mu).all()
            and np.isfinite(expected).all() and (np.asarray(expected) >= 0).all(), 'Ratio moments')
    return float(brentq(lambda r: np.maximum((2*mu-r*np.arange(1, 11)).max(1), 0).sum()
                       - r*expected.sum(), 0., 1., xtol=1e-14))


def cutoff(scores):
    scores = np.asarray(scores, float)
    require(scores.shape == (4096,) and np.isfinite(scores).all(), '4096 finite H0 scores required')
    value = float(np.sort(scores)[3892])
    return dict(cutoff=value, n=4096, tail=204, sorted_index=3892, strict=True,
                calibration_exceedances=int((scores > value).sum()), nominal_pfa=.05)


def ls_choices(rss, threshold=0.):
    rss = np.asarray(rss, float)
    require(rss.ndim == 2 and rss.shape[1] == 11 and np.isfinite(rss).all() and (rss >= 0).all()
            and (rss[:, 0] > 0).all() and np.isfinite(threshold), 'LS RSS/cutoff')
    gain = -256*np.log(np.maximum(rss[:, 1:]/rss[:, :1], 1e-300))
    scores = (gain/(4*np.arange(1, 11)*np.log(256))).max(1)
    # Exact paper multiplication order and K0 tie; do NOT replace by normalized argmax.
    utility = np.column_stack((np.zeros(len(rss)), gain))-threshold*4*np.arange(11)*np.log(256)
    return utility.argmax(1), scores


def match(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    require(pred.shape == (len(pred), 2) and truth.shape == (len(truth), 2)
            and np.isfinite(pred).all() and np.isfinite(truth).all(), 'Coordinates')
    tp = 0
    if len(pred) and len(truth):
        distance = np.linalg.norm((pred[:, None]-truth[None])/[64., 256.], axis=-1)
        i, j = linear_sum_assignment(distance); tp = int((distance[i, j] < .05).sum())
    return np.array([tp, len(pred)-tp, len(truth)-tp], float)


def count_rows(parameters, choices, truth, k):
    require(len(parameters) == len(choices) == len(truth) == len(k), 'Unpaired records')
    for a in (np.asarray(choices), np.asarray(k)):
        require(a.ndim == 1 and np.issubdtype(a.dtype, np.integer) and ((a >= 0) & (a <= 10)).all(), 'Counts')
    return np.array([match(p[c-1, :c] if c else np.empty((0, 2)), t[:n]) for p, c, t, n in zip(parameters, choices, truth, k)])


def f1(total):
    total = np.asarray(total); den = 2*total[..., 0]+total[..., 1]+total[..., 2]
    return np.divide(2*total[..., 0], den, out=np.zeros_like(den, dtype=float), where=den != 0)


def wilson(success, n):
    require(0 <= success <= n and n > 0, 'Binomial counts')
    z = 1.959963984540054; p = success/n; den = 1+z*z/n
    mid = (p+z*z/(2*n))/den; rad = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [0. if success == 0 else float(max(0., mid-rad)), 1. if success == n else float(min(1., mid+rad))]


def summarize(rows):
    rows = np.asarray(rows)
    require(rows.ndim == 2 and rows.shape[1] == 3 and len(rows) > 0 and np.isfinite(rows).all()
            and (rows >= 0).all() and (rows == np.floor(rows)).all(), 'Records')
    tp, fp, fn = rows.sum(0)
    out = dict(n=len(rows), tp=int(tp), fp=int(fp), fn=int(fn), f1=float(f1([tp, fp, fn])),
               precision=float(tp/max(tp+fp, 1)), recall=float(tp/max(tp+fn, 1)), fp_per_record=float(fp/len(rows)))
    if tp+fn == 0:
        nonempty = int((rows[:, :2].sum(1) > 0).sum())
        out.update(nonempty=nonempty, pfa=nonempty/len(rows), pfa_ci95=wilson(nonempty, len(rows)))
    return out


def paired_report(records, draws=BOOTSTRAPS, seed=SEED):
    arms = tuple(records); has_ls = arms[-1] == 'LS'; stop = len(arms)-int(has_ls)
    require(arms[0] == 'baseline' and stop >= 2
            and set(arms[1:stop]) <= set(VARIANTS) and draws > 0, 'Baseline/deletions[/LS] order')
    arrays = np.stack([records[a] for a in arms], axis=1); point = f1(arrays.sum(0))
    rng = np.random.Generator(np.random.PCG64(seed)); boot = []
    for start in range(0, draws, 50):
        ids = rng.integers(len(arrays), size=(min(50, draws-start), len(arrays)))
        boot.append(f1(arrays[ids].sum(1)))
    samples = np.concatenate(boot)
    pairs = [(i, 0) for i in range(1, stop)]
    if has_ls: pairs += [(i, stop) for i in range(stop)]
    return dict(arms={a: dict(summarize(records[a]), f1_ci95=np.quantile(samples[:, i], [.025, .975]).tolist()) for i, a in enumerate(arms)},
                paired_differences={arms[i]+' minus '+arms[j]: dict(difference=float(point[i]-point[j]),
                    ci95=np.quantile(samples[:, i]-samples[:, j], [.025, .975]).tolist()) for i, j in pairs},
                bootstrap=dict(draws=draws, seed=seed, generator='PCG64', block=50, paired_all_arms=True,
                               unit='record within this cell only', simultaneous_intervals=False))


def truth_arrays(z, n, noise=False):
    require(z['truth'].shape == (n, 10, 2) and z['truth'].dtype == np.float64 and np.isfinite(z['truth']).all(), 'Truth coordinates')
    k = z['k']
    require(k.shape == (n,) and np.issubdtype(k.dtype, np.integer) and ((k >= 0) & (k <= 10)).all(), 'Truth counts')
    require(not noise or (k == 0).all(), 'Noise labels')


def evaluation(folder, b, deletion=False):
    done, rep = b.json(folder/'done.json'), b.json(folder/'replay.json')
    require(done['status'] == 'complete' and rep['status'] == 'passed' and rep['all27_exact'] is True
            and rep['done_sha256'] == b.bind(folder/'done.json'), 'Evaluation/replay completion')
    ignored = ('status', 'seconds', 'execution', 'done_sha256', 'all27_exact', 'all5_fields_exact')
    require({k: v for k, v in rep.items() if k not in ignored} == {k: v for k, v in done.items() if k not in ignored}, 'Replay differs')
    identity = done['identity']; b.verify(identity['sources'])
    require(done['ratio'] == RATIO and done['batch_size'] == 16 and done['fresh_forward_records'] == sum(GROUPS.values()), 'Coverage/rule')
    require(done['state_sha256_before'] == done['state_sha256_after'] == done['actual_model']['state_sha256'], 'State mutation')
    rows = {r['tag']: r for r in done['groups']}
    require(len(done['groups']) == len(GROUPS) and set(rows) == set(GROUPS), 'All27 groups')
    for tag, n in GROUPS.items():
        row = rows[tag]; path = folder/'detection'/(tag+'.npz')
        require(row['n'] == n and row['status'] == 'complete' and row['identity'] == identity, 'Group identity')
        b.bind(path, row['output_sha256']); b.bind(path.with_suffix('.json'), row['output_sidecar_sha256'])
        require(b.json(path.with_suffix('.json')) == {k: v for k, v in row.items() if k != 'output_sidecar_sha256'}, 'Group sidecar')
    if deletion:
        require(rep['all5_fields_exact'] is True and done['training_stages'] == 4 and done['inference_stages'] == 2
                and done['full_two_stage_forward'] is True and done['parent_s2_parameters_exact'] is True, 'Deletion stages/physics')
    return done, rows


def metadata(study, reference, data, variants, b):
    protocol = b.json(HERE/'protocol.json'); prep, pf = (b.json(study/name) for name in ('prepared.json', 'preflight.json'))
    require(protocol['variants'] == ['baseline', *VARIANTS] and protocol['new_training_variants'] == list(VARIANTS)
            and protocol['parameters'] == PARAMETERS and protocol['training']['stages'] == 4
            and protocol['training']['inference_stages'] == 2, 'Registered protocol')
    require(prep['status'] == 'prepared' and pf['status'] == 'passed' and prep['protocol_sha256'] == b.bind(HERE/'protocol.json')
            and pf['prepared_sha256'] == b.bind(study/'prepared.json') and pf['sources'] == prep['sources']
            and pf['inputs'] == prep['inputs'], 'Preparation/preflight')
    b.verify(prep['sources']); b.verify(prep['inputs'])
    for name in ('protocol.json', 'model.py', 'test_model.py', 'train.py', 'test_train.py'):
        require(prep['sources'].get((HERE/name).relative_to(ROOT).as_posix()) == b.bind(HERE/name), 'Prepared source closure')
    for split in ('train', 'validation'): b.bind(data/(split+'_queries.npz'), protocol['data'][split+'_queries_sha256'])
    stage = study.parent/'f1_core_stages_20261130'; parent, prows = evaluation(stage/'evaluation', b)
    require(parent['identity']['checkpoint_sha256'] == prep['parent_checkpoint_sha256'] == protocol['initial_parent']['checkpoint_sha256']
            and parent['levels'] == ['s1', 's2', 's3', 's4'] and parent['full_four_stage_forward'] is True
            and parent['prefix_equivalence']['all_exact'] is True and parent['s4_width_cache_exact'] is True
            and parent['actual_model']['parameters'] == 66022, 'Parent s2 identity/prefix')
    b.bind(parent['identity']['checkpoint_path'], prep['parent_checkpoint_sha256'])
    b.bind(stage/'validation/predictions.npz', parent['validation']['sha256'])
    b.bind(data/'validation_queries.npz', parent['validation']['input_sha256'])
    b.bind(stage/'validation/predictions.json', parent['validation']['sidecar_sha256'])
    oldaudit = b.json(stage/'score/audit.json'); require(oldaudit['status'] == 'passed', 'Parent score audit')
    for name in ('summary.json', 'record_counts.npz', 'decisions.npz'): b.bind(stage/'score'/name, oldaudit['output_hashes'][name])
    b.bind(stage/'selection.json', oldaudit['selection_sha256'] if 'selection_sha256' in oldaudit else None)
    refdone = b.json(reference/'compact/predictions/compact_fixed/done.json')
    require(refdone['status'] == 'complete', 'Paper reference completion')
    b.bind(reference/'compact/predictions/compact_fixed/done.json', parent['identity']['reference_done_sha256'])
    for tag, row in prows.items():
        path = reference/'detection'/(tag+'.npz'); b.bind(path, row['input_sha256'])
        b.bind(path.with_suffix('.json'), row['input_sidecar_sha256']); meta = b.json(path.with_suffix('.json'))
        require(meta['status'] == 'complete' and meta['sha256'] == row['input_sha256']
                and meta['spec']['tag'] == tag and meta['spec']['n'] == GROUPS[tag], 'Paper reference group')
        b.verify(meta['source_sha256'])
    reports, details, checkpoints = {'baseline': parent}, {}, [prep['parent_checkpoint_sha256']]
    closure = dict(prep['sources']); closure.update(parent['identity']['sources'])
    for name in ('evaluate.py', 'test_evaluate.py'):
        closure[(HERE/name).relative_to(ROOT).as_posix()] = b.bind(HERE/name)
    for arm in variants:
        folder = study/arm; done = b.json(folder/'done.json'); manifest = b.json(folder/'manifest.json')['files']
        required = {'model.pth', 'initial_state.pth', 'final_state.pth', 'done.json', 'history.json', 'tensor_audit.json',
                    'initialization.json', 'validation_predictions.npz', 'fourstage_validation_predictions.npz'}
        require(required <= set(manifest), 'Training manifest incomplete')
        for name, digest in manifest.items():
            require(Path(name).name == name and name not in ('.', '..', 'manifest.json'), 'Manifest traversal')
            b.bind(folder/name, digest)
        audit = b.json(study/'training_audit'/(arm+'.json')); b.verify(audit['file_hashes'])
        audit_inputs = {b.resolve(p): h for p, h in audit['file_hashes'].items()}
        require(all(audit_inputs.get(p.resolve()) == b.bind(p) for p in
                    (HERE/'audit_training.py', study/'prepared.json', folder/'manifest.json', folder/'model.pth')), 'CPU audit input closure')
        require(done['status'] == 'complete' and done['variant'] == audit['variant'] == arm and audit['status'] == 'passed'
                and done['parameters'] == audit['parameters'] == PARAMETERS[arm] and done['selected_epoch'] == audit['selected_epoch']
                and done['checkpoint_sha256'] == audit['checkpoint_sha256'] == b.bind(folder/'model.pth')
                and audit['retained_initial_tensors_byte_exact'] is True and audit['all_optimizer_step_counters'] == 2560
                and audit['all4stage_guard_choices_parent_exact'] is True and audit['gpu'] is False
                and audit['model_forward'] is False and audit['optimizer_steps_by_auditor'] == 0, 'CPU training audit')
        require(done['training_stages'] == 4 and done['inference_stages'] == 2 and done['epoch'] == 40 and done['updates'] == 2560
                and done['sources'] == prep['sources'] and done['prepared_sha256'] == b.bind(study/'prepared.json')
                and done['preflight_sha256'] == b.bind(study/'preflight.json') and done['candidate_selected'] is False
                and done['selection_rule'] == 'earliest_strict_minimum_fourstage_composite_not_F1'
                and done['all512_selected_twostage_outputs_replayed'] is True and done['all512_twostage_parameters_parent_exact'] is True, 'Training binding')
        report, rows = evaluation(study/'evaluation'/arm, b, deletion=True); identity = report['identity']; b.verify(identity['inputs'])
        required_inputs = {b.resolve(p): h for p, h in prep['inputs'].items()}
        required_inputs.update({(folder/name).resolve(): h for name, h in manifest.items()})
        for p in (study/'prepared.json', study/'preflight.json', folder/'manifest.json'):
            required_inputs[p.resolve()] = b.bind(p)
        actual_inputs = {b.resolve(p): h for p, h in identity['inputs'].items()}
        require(all(actual_inputs.get(p) == h for p, h in required_inputs.items()), 'Evaluator input closure')
        require(identity['sources'] == closure and identity['variant'] == report['variant'] == arm
                and identity['protocol_sha256'] == prep['protocol_sha256']
                and identity['prepared_sha256'] == b.bind(study/'prepared.json') and identity['preflight_sha256'] == b.bind(study/'preflight.json')
                and identity['checkpoint_sha256'] == done['checkpoint_sha256'] and identity['training_done_sha256'] == b.bind(folder/'done.json')
                and identity['training_manifest_sha256'] == b.bind(folder/'manifest.json') and identity['parent_identity'] == parent['identity']
                and identity['parent_evaluation_done_sha256'] == b.bind(stage/'evaluation/done.json')
                and identity['parent_evaluation_replay_sha256'] == b.bind(stage/'evaluation/replay.json'), 'Current evaluator closure/bindings')
        require(report['actual_model']['parameters'] == PARAMETERS[arm] and report['actual_model']['inference_stages'] == 2
                and report['actual_model']['training_stages'] == 4
                and identity['selected_state_sha256'] == done['selected_state_sha256'] == report['actual_model']['state_sha256'], 'Actual model')
        require(b.resolve(identity['checkpoint_path']) == (folder/'model.pth').resolve(), 'Checkpoint path')
        if identity['training_audit_sha256'] is not None:
            b.bind(study/'training_audit'/(arm+'.json'), identity['training_audit_sha256'])
        for tag, row in rows.items():
            require(row['input_sha256'] == prows[tag]['input_sha256'] and row['parent_output_sha256'] == prows[tag]['output_sha256']
                    and row['parent_sidecar_sha256'] == prows[tag]['output_sidecar_sha256'] and row['inference_stages'] == 2
                    and row['state_sha256_before'] == row['state_sha256_after'] == done['selected_state_sha256']
                    and row['parent_s2_parameters_exact'] is True, 'Paired physical evidence')
        reports[arm] = report; details[arm] = dict(parameters=PARAMETERS[arm], removed_parameters=66022-PARAMETERS[arm],
            removed_tensor_names=audit['removed_tensor_names'], intervention=protocol['interventions'][arm], checkpoint_sha256=done['checkpoint_sha256'])
        checkpoints.append(done['checkpoint_sha256'])
    require(len(set(checkpoints)) == len(checkpoints), 'Deletion checkpoints must differ from each other and baseline')
    for name in ('score.py', 'test_score.py', 'audit_training.py'): b.bind(HERE/name)
    return stage, reports, details


def freeze_choices(dest, name, choices, metadata, b):
    save(dest/(name+'.npz'), choices); digest = b.bind(dest/(name+'.npz'))
    frozen = dict(metadata, frozen_at=stamp(), choices_sha256=digest, bindings=dict(b.files), **ABSENCE)
    dump(dest/(name+'_metadata.json'), frozen); b.bind(dest/(name+'_metadata.json'))
    return frozen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'reference', 'development', 'output'): ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, required=True)
    args = ap.parse_args(argv); study, reference, data, dest = (p.resolve() for p in (args.study, args.reference, args.development, args.output))
    require(not dest.exists(), 'Refuse to overwrite score output')
    require(len(set(args.variants)) == len(args.variants), 'Duplicate variants')
    b = Bindings(); stage, reports, details = metadata(study, reference, data, args.variants, b)
    networks = ('baseline', *args.variants); arms = (*networks, 'LS')
    dev = {a: load_prediction(stage/'validation/predictions.npz' if a == 'baseline' else study/a/'validation_predictions.npz',
                             512, b, a == 'baseline') for a in networks}
    for a in networks: exact(dev[a]['parameters'], dev['baseline']['parameters'])
    parameters, decisions, calibration = {}, {}, {}
    for tag, n in GROUPS.items():
        z = {a: load_prediction(stage/'evaluation/detection'/(tag+'.npz') if a == 'baseline' else study/'evaluation'/a/'detection'/(tag+'.npz'),
                               n, b, a == 'baseline') for a in networks}
        for a in networks: exact(z[a]['parameters'], z['baseline']['parameters'])
        ls = b.npz(reference/'detection'/(tag+'.npz'), ['ls_path', 'ls_rss'])
        require(ls['ls_path'].shape == (n, 10, 10, 2) and ls['ls_path'].dtype == np.float64, 'LS path')
        for j in range(10):
            require(np.isfinite(ls['ls_path'][:, j, :j+1]).all() and np.isnan(ls['ls_path'][:, j, j+1:]).all(), 'LS active/padding')
        if tag == 'calibration_noise':
            calibration = {a: cutoff(decide(z[a]['mu'])[1]) for a in networks}
            calibration['LS'] = cutoff(ls_choices(ls['ls_rss'])[1])
            for a in networks:
                expected = reports[a]['calibration']['s2'] if a == 'baseline' else reports[a]['calibration']
                require(all(calibration[a][k] == v for k, v in expected.items()), 'Evaluator calibration')
        for a in arms:
            key = a+'|'+tag; parameters[key] = ls['ls_path'] if a == 'LS' else z['baseline']['parameters']
            choice, scores = ls_choices(ls['ls_rss'], calibration[a]['cutoff']) if a == 'LS' else decide(z[a]['mu'], cutoff=calibration[a]['cutoff'])
            decisions[key+'|selected_count'], decisions[key+'|nonempty_score'] = choice, scores
    for a in networks:
        decisions[a+'|development|selected_count'], decisions[a+'|development|nonempty_score'] = decide(dev[a]['mu'], cutoff=calibration[a]['cutoff'])
    dest.mkdir(parents=True, exist_ok=False)
    frozen = freeze_choices(dest, 'decisions', decisions, dict(scope=SCOPE, arms=arms, groups=GROUPS, ratio=RATIO,
        calibration=calibration, phase='PRIMARY deployment; before any labels', any_truth_loaded=False, development_labels_loaded=False), b)
    labels_opened = stamp(); require(frozen['frozen_at']['unix_ns'] < labels_opened['unix_ns'], 'Primary freeze order')
    k = b.npz(data/'validation_queries.npz', ['k'])['k']
    require(k.shape == (512,) and np.issubdtype(k.dtype, np.integer) and (k == 0).sum() == 42 and ((k > 0) & (k <= 10)).sum() == 470, 'Old512 split')
    legacy, legacy_rules = {}, {}
    for a in networks:
        ratio = development_ratio(dev[a]['mu'], dev[a]['expected']); scores = decide(dev[a]['mu'], ratio)[1]
        threshold = max(0., float(np.sort(scores[k == 0])[-3]))
        legacy[a+'|selected_count'], legacy[a+'|nonempty_score'] = decide(dev[a]['mu'], ratio, threshold)
        legacy_rules[a] = dict(ratio=ratio, h0_cutoff=threshold)
    secondary = freeze_choices(dest, 'legacy_development_decisions', legacy, dict(rules=legacy_rules,
        phase='SECONDARY legacy screen; NOT the primary operating point', development_labels_loaded=True,
        truth_coordinates_loaded=False, h0_records=42, third_largest=True, development_labels_opened_at=labels_opened), b)
    truth_opened = stamp(); require(secondary['frozen_at']['unix_ns'] < truth_opened['unix_ns'], 'Secondary freeze order')
    truth = b.npz(data/'validation_queries.npz', ['truth', 'k', 'snr']); truth_arrays(truth, 512); exact(k, truth['k'])
    masks = dict(signal=k > 0, noise=k == 0, all=np.ones(512, bool))
    development, development_paired, saved = {}, {}, {}
    for label, choices in (('primary_deployment', decisions), ('secondary_legacy_screen', legacy)):
        development[label] = {}
        for a in networks:
            key = a+'|development|selected_count' if label == 'primary_deployment' else a+'|selected_count'
            rows = count_rows(dev[a]['parameters'], choices[key], truth['truth'], k)
            development[label][a] = {m: summarize(rows[mask]) for m, mask in masks.items()}
            saved[a+'|development|'+label] = rows
        development_paired[label] = paired_report({a: saved[a+'|development|'+label][k > 0] for a in networks})
    oldsummary = b.json(stage/'score/summary.json'); b.bind(stage/'selection.json', oldsummary['selection_sha256'])
    parent_selection = b.json(stage/'selection.json'); parentdev = parent_selection['development']['s2']
    require(all(legacy_rules['baseline'][key] == parentdev[key] for key in legacy_rules['baseline']), 'Parent legacy rule')
    require(all(development['secondary_legacy_screen']['baseline'][key] == parentdev[key] for key in masks), 'Parent legacy metrics')
    require(oldsummary['ratio'] == RATIO and oldsummary['calibration']['s2'] == calibration['baseline'], 'Parent score rule')
    oldcounts = b.npz(stage/'score/record_counts.npz'); olddecisions = b.npz(stage/'score/decisions.npz')
    groups = {}
    for tag, n in GROUPS.items():
        truth = b.npz(reference/'detection'/(tag+'.npz'), ['truth', 'k']); truth_arrays(truth, n, tag.endswith('_noise'))
        records = {a: count_rows(parameters[a+'|'+tag], decisions[a+'|'+tag+'|selected_count'], truth['truth'], truth['k']) for a in arms}
        for suffix in ('selected_count', 'nonempty_score'): exact(decisions['baseline|'+tag+'|'+suffix], olddecisions['s2|'+tag+'|'+suffix])
        exact_counts(records['baseline'], oldcounts['s2|'+tag]); groups[tag] = paired_report(records)
        require(groups[tag]['arms']['baseline'] == oldsummary['groups'][tag]['arms']['s2'], 'Parent s2 summary/CI: '+tag)
        groups[tag]['role'] = 'calibration reuse, NOT test Pfa' if tag == 'calibration_noise' else 'reused regression cell'
        saved.update({a+'|'+tag: records[a] for a in arms})
    save(dest/'record_counts.npz', saved)
    dump(dest/'summary.json', dict(status='complete', scope=SCOPE, arms=arms, variants=args.variants, groups=groups,
        calibration=calibration, ratio=RATIO, development=development, development_h1_paired=development_paired, secondary_legacy_rules=legacy_rules,
        models=dict(baseline=dict(parameters=66022, removed_parameters=0, reused=True), **details), training_stages=4, inference_stages=2,
        statistical_arm_cells=len(GROUPS)*len(arms), paired_differences=len(GROUPS)*(2*len(args.variants)+1), cross_cell_pooling=False,
        timing_measured_by_scorer=False, operating_points_equal=False, primary_independent_of_legacy=True,
        development_policy=dict(primary='fixed deployment ratio + own4096 H0 cutoff',
            secondary='model-specific expected-ratio root + max(0, third-largest of old42 H0), diagnostic only',
            signal_records=470, noise_records=42, baseline_primary_need_not_equal_prior_legacy=True),
        interpretation='Same physical libraries, neural outputs may differ. Actual Pfa is reported, not assumed equal. CI crossing zero is not equivalence. Single deletions do not finish all remaining ablations.', **ABSENCE))
    for name in ('summary.json', 'record_counts.npz'): b.bind(dest/name)
    b.finish()
    dump(dest/'audit.json', dict(status='passed', bindings=b.files, source_input_output_end_recheck=True,
        physical_parameters_byte_exact_all27_and512=True, parent_s2_decisions_counts_ci_exact=True,
        primary_decisions_frozen_at=frozen['frozen_at'], first_development_labels_opened_at=labels_opened,
        secondary_decisions_frozen_at=secondary['frozen_at'], first_truth_coordinates_opened_at=truth_opened,
        primary_choices_before_any_labels=True, secondary_uses_old_development_h0_labels=True,
        all_choices_before_truth_coordinates=True, checkpoint_tensor_deserialization=False, producer_import=False,
        model_forward=False, gpu=False, confirmation_data_used=False,
        output_hashes={p.name: sha(p) for p in dest.iterdir()}, finished_at=stamp(), **ABSENCE))
    print(json.dumps(dict(selected=None, mixed={a: groups['mixed']['arms'][a]['f1'] for a in arms})))


if __name__ == '__main__': main()
