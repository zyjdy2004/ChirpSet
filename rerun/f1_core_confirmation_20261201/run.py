"""New-observation confirmation of the ff48 core: generate, run, verify.

Owns only this file and test_run.py. `generate` reproduces the paper detection
generator verbatim (seed_base 907211) and aborts on archived-signal collisions.
`run` evaluates the frozen ff48 checkpoint at stages 2 and 4 plus the paper's
Iterative LS; `verify` rebinds every saved array, the state hash, and the exact
stage-2 prefix of a fresh stages-4 pass. No module-level torch import.
"""
from pathlib import Path
import argparse, hashlib, os, sys, time
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from rerun.multicomponent_f1.count_branch_decision import moments
from rerun.f1_core_search_20261130 import evaluate as search
sha, read, dump = search.sha, search.read, search.dump
FIELDS = search.FIELDS
CHECKPOINT = '0cf50dba450aa9f59a4d68900b1489bb9a8f1a6561e9ef5824b9a1dd6472906e'
BASE = ('signals', 'truth', 'k', 'snr')
FORMATS = {'signals': ((128,), np.complex128), 'truth': ((10, 2), np.float64), 'k': ((), np.int64), 'snr': ((), np.float64)}


def require_sha(path, expected):
    got = sha(path); assert got == expected, f'{path}: sha256 {got} != {expected}'; return got


def array_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def signal_sha(s):
    a = np.ascontiguousarray(s, np.complex128); assert a.shape == (128,)
    return hashlib.sha256(a.tobytes()).hexdigest()


def save_npz(path, arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f: np.savez_compressed(f, **arrays)


def specs(data):
    g = data['groups']
    return [dict(tag='calibration_noise', n=g['calibration_noise']['n'], k=0, kind='noise'), dict(tag='test_noise', n=g['test_noise']['n'], k=0, kind='noise'), dict(tag='mixed', kind='mixed', n=g['mixed']['n'], k=list(g['mixed']['k']), snr=list(g['mixed']['snr']), close=g['mixed'].get('close_pair_ratio', .3))]


def generate_group(g, seed):
    """The paper's generate(), verbatim, with explicit output dtypes."""
    from gen_data_unified import SharedSignalGenerator
    np.random.seed(seed); gen = SharedSignalGenerator(); signals = []; truth = []; ks = []; snrs = []
    for i in range(g['n']):
        if g['k'] == 0: signal = (np.random.randn(128)+1j*np.random.randn(128))/np.sqrt(2); t = np.zeros((10, 2)); k = 0; snr = np.nan
        else:
            snr = float(np.random.uniform(*g['snr'])) if isinstance(g['snr'], list) else float(g['snr'])
            k = int(np.random.randint(g['k'][0], g['k'][1]+1)) if isinstance(g['k'], list) else g['k']
            while True:
                p = gen.generate_sample_params(k, close_pair_ratio=g.get('close', .3))
                if np.all(np.abs(p['f_params']) <= 32) and np.all(np.abs(p['gamma_params']) <= 64): break
            amp = list(np.random.uniform(*g['amp'], k)) if 'amp' in g else p['A_params']
            signal = gen.generate_signal(p['f_params'], p['gamma_params'], amp, snr); t = np.zeros((10, 2)); t[:k] = np.column_stack((p['f_params'], p['gamma_params']))
        signals.append(signal); truth.append(t); ks.append(k); snrs.append(snr)
        if g['n'] > 512 and (i+1) % 512 == 0: print('CONFIRM_GENERATE', g['tag'], i+1, flush=True)
    return dict(signals=np.asarray(signals, np.complex128), truth=np.asarray(truth, np.float64), k=np.asarray(ks, np.int64), snr=np.asarray(snrs, np.float64))


def archive_files():
    det = [ROOT/'TSP_review/ojsp_selected_20261126/results/detection', ROOT/'results/ojsp_selected_20261126/results/detection', ROOT/'results/ojsp_selected_20261126/detection']
    qry = [ROOT/'TSP_review/multicomponent_f1/frft_set_01', ROOT/'results/multicomponent_f1/frft_set_01']
    d = next((p for p in det if p.is_dir()), None); q = next((p for p in qry if p.is_dir()), None)
    if d is None or q is None: raise FileNotFoundError('archived detection/frft_set_01 signals missing')
    files = sorted(d.glob('*.npz')) + [q/f'{s}_queries.npz' for s in ('train', 'validation')]
    assert len(files) >= 3 and all(p.is_file() for p in files); return files


def archived_hashes(files):
    out = set()
    for p in files:
        with np.load(p, allow_pickle=False) as z: x = z['signals']
        assert x.ndim == 2 and x.shape[1] == 128, x.shape; out.update(signal_sha(s) for s in x)
    assert out, 'archive has no signals'; return out


def dedup_check(new, archived):
    assert archived, 'archive set is empty'; seen = set(); bad = []
    for h in new:
        if h in seen or h in archived: bad.append(h)
        seen.add(h)
    if bad: raise RuntimeError(f'signal hash collision: {len(bad)} duplicate(s), first {bad[0]}')
    return archived | seen


def generate(out):
    P = read(HERE/'protocol.json'); files = archive_files(); archived = archived_hashes(files)
    data = out/'data'; built = []; new = []
    for i, spec in enumerate(specs(P['data'])):
        seed = P['data']['seed_base'] + i; d = generate_group(spec, seed); hs = [signal_sha(s) for s in d['signals']]; built.append((spec, seed, d, hs)); new += hs
        print('CONFIRM_GROUP_GENERATED', spec['tag'], len(hs), flush=True)
    union = dedup_check(new, archived); rows = {}; data.mkdir(parents=True, exist_ok=False)
    for spec, seed, d, hs in built:
        tag = spec['tag']; path = data/(tag+'.npz'); save_npz(path, d)
        hist = {str(int(v)): int(c) for v, c in zip(*np.unique(d['k'], return_counts=True))}
        rows[tag] = dict(tag=tag, n=len(d['k']), seed=seed, signal_count=len(hs), k_histogram=hist, signals_sha256=array_sha(d['signals']), hashset_sha256=hashlib.sha256(''.join(sorted(hs)).encode()).hexdigest(), sha256=sha(path))
    counts = {r['tag']: r['n'] for r in rows.values()}; counts['total'] = sum(counts.values())
    sources = {p: sha(ROOT/p) for p in ('gen_data_unified.py', 'rerun/f1_core_confirmation_20261201/run.py')}
    dump(data/'manifest.json', dict(status='complete', seed_base=P['data']['seed_base'], protocol_sha256=sha(HERE/'protocol.json'), counts=counts, groups=rows, dedup=dict(archived_files=len(files), archived_signals=len(archived), new_signals=len(new), dedup_set_size=len(union), collisions=0, hashset_sha256=hashlib.sha256(''.join(sorted(union)).encode()).hexdigest()), generator_sources=sources, archive_sources=[p.relative_to(ROOT).as_posix() for p in files]))
    print('CONFIRM_GENERATE_COMPLETE', len(new), len(union), flush=True)


def qualify(study):
    from rerun.f1_core_width_20261130 import evaluate as width
    return width.qualify(Path(study), 'ff48')


def load_model(study):
    import torch
    from rerun.f1_core_width_20261130.model import WidthCore
    path = Path(study)/'ff48/model.pth'; require_sha(path, CHECKPOINT); ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck['variant'] == 'ff48' and ck['epoch'] == 40
    model = WidthCore('ff48'); model.load_state_dict(ck['model'], strict=True)
    for name, value in model.state_dict().items(): assert torch.equal(value, ck['model'][name]), name
    model = model.cuda().eval(); assert model.stages == 4 and len(model.state_dict()) == 40 and sum(p.numel() for p in model.parameters()) == 66022
    return model, search.state_hash(model), path


def runtime():
    import platform, scipy, torch
    assert torch.cuda.is_available(), 'CUDA is required for run/verify'; torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), threads=2, tf32_matmul=False, tf32_cudnn=False)


def stage_fields(model, signals, stages):
    import torch
    from frft_set_model import observation_queries
    model.stages = stages
    with torch.no_grad():
        x = torch.as_tensor(signals, device='cuda', dtype=torch.complex64); out = model(x, *observation_queries(x))
    assert len(out) == stages; rows = []
    for p, q, logits in out:
        row = dict(parameters=p.detach().cpu().numpy(), quality=q.detach().cpu().numpy(), cardinality=logits.softmax(-1).detach().cpu().numpy())
        row['mu'], row['expected'] = moments(row['quality'], row['cardinality']); rows.append(row)
    return rows


def network_fields(model, signals, stages):
    parts = {k: [] for k in FIELDS}
    for start in range(0, len(signals), 16):
        row = stage_fields(model, signals[start:start+16], stages)[-1]
        for k in FIELDS: parts[k].append(row[k])
        print('CONFIRM_FORWARD', stages, min(start+16, len(signals)), flush=True)
    return {k: np.concatenate(v) for k, v in parts.items()}


def ls_fields(signals):
    import torch
    from rerun.gidlund_20261124.ls_detection import DetectionLS, fit_path
    solver = DetectionLS(); paths = []; rss = []
    for start in range(0, len(signals), 32):
        x = torch.as_tensor(signals[start:start+32], device='cuda', dtype=torch.complex128); p, r = fit_path(solver, x, max_components=10); paths.append(p); rss.append(r)
        print('CONFIRM_LS', min(start+32, len(signals)), flush=True)
    return np.concatenate(paths), np.concatenate(rss)


def check_schema(d, n):
    keys = set(BASE) | {'ls_path', 'ls_rss'} | {f'{p}|{f}' for p in ('network2', 'network4') for f in FIELDS}; assert set(d) == keys, set(d) ^ keys
    for name, (tail, dtype) in FORMATS.items():
        a = d[name]; assert a.dtype == dtype and a.shape == (n,)+tail, name
    assert np.isfinite(d['signals']).all() and np.isfinite(d['truth']).all() and ((d['k'] >= 0) & (d['k'] <= 10)).all()
    assert np.isnan(d['snr'][d['k'] == 0]).all() and np.isfinite(d['snr'][d['k'] > 0]).all()
    for i, k in enumerate(d['k']): assert not d['truth'][i, k:].any()
    for p in ('network2', 'network4'): search.validate_outputs({f: d[f'{p}|{f}'] for f in FIELDS}, n)
    lp, rss = d['ls_path'], d['ls_rss']; assert lp.dtype == np.float64 and lp.shape == (n, 10, 10, 2), 'ls_path'
    assert rss.dtype == np.float64 and rss.shape == (n, 11) and np.isfinite(rss).all(), 'ls_rss'
    for j in range(1, 11): assert np.isfinite(lp[:, j-1, :j]).all() and np.isnan(lp[:, j-1, j:]).all(), j


def prefix_check(stage2, stage4, saved2, saved4):
    assert len(stage2) == 2 and len(stage4) == 4
    for i in range(2): search.exact(stage2[i], stage4[i])
    search.exact(stage2[-1], saved2); search.exact(stage4[-1], saved4)


def run(out, widthstudy):
    P = read(HERE/'protocol.json'); assert P['candidate']['checkpoint_sha256'] == CHECKPOINT
    data = out/'data'; manifest = read(data/'manifest.json'); assert manifest['protocol_sha256'] == sha(HERE/'protocol.json')
    res = out/'results'; assert not res.exists(), f'refuse to overwrite {res}'; res.mkdir(parents=True)
    _, ckpt, wid = qualify(widthstudy); require_sha(ckpt, CHECKPOINT); done = read(Path(ckpt).parent/'done.json')
    assert done['epoch'] == 40 and done['updates'] == 2560 and done['all512_selected_outputs_replayed'] and done['checkpoint_sha256'] == CHECKPOINT
    model, state, _ = load_model(widthstudy); env = runtime(); started = time.monotonic(); rows = []
    identity = dict(width=wid, protocol_sha256=sha(HERE/'protocol.json'), manifest_sha256=sha(data/'manifest.json'), checkpoint_sha256=CHECKPOINT)
    for i, spec in enumerate(specs(P['data'])):
        tag = spec['tag']; raw = data/(tag+'.npz'); assert sha(raw) == manifest['groups'][tag]['sha256'], tag
        with np.load(raw, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
        assert set(d) == set(BASE), set(d); start = search.state_hash(model)
        n2 = network_fields(model, d['signals'], 2); n4 = network_fields(model, d['signals'], 4); lp, lr = ls_fields(d['signals']); end = search.state_hash(model)
        assert start == end == state; arrays = dict(d)
        arrays.update({f'network2|{k}': v for k, v in n2.items()}); arrays.update({f'network4|{k}': v for k, v in n4.items()}); arrays['ls_path'] = lp; arrays['ls_rss'] = lr
        check_schema(arrays, len(d['k'])); path = res/(tag+'.npz'); save_npz(path, arrays)
        row = dict(status='complete', tag=tag, n=len(d['k']), seed=P['data']['seed_base']+i, spec=spec, identity=identity, checkpoint_sha256=CHECKPOINT, protocol_sha256=identity['protocol_sha256'], state_sha256_before=start, state_sha256_after=end, runtime=env, row_counts=dict(records=len(d['k']), network2=len(n2['mu']), network4=len(n4['mu']), ls_path=len(lp), ls_rss=len(lr)), input_sha256=sha(raw), output_sha256=sha(path), array_sha256={k: array_sha(v) for k, v in arrays.items()}, seconds=time.monotonic()-started)
        side = res/(tag+'.json'); dump(side, row); row['sidecar_sha256'] = sha(side); rows.append(row)
        print('CONFIRM_RUN_GROUP', tag, row['n'], flush=True)
    assert search.state_hash(model) == state
    dump(res/'run.json', dict(status='complete', protocol_sha256=identity['protocol_sha256'], manifest_sha256=identity['manifest_sha256'], checkpoint_sha256=CHECKPOINT, identity=identity, groups=rows, state_sha256=state, runtime=env, seconds=time.monotonic()-started))
    print('CONFIRM_RUN_COMPLETE', len(rows), flush=True)


def verify(out, widthstudy):
    P = read(HERE/'protocol.json'); data = out/'data'; res = out/'results'; manifest = read(data/'manifest.json')
    assert manifest['seed_base'] == P['data']['seed_base'] and manifest['protocol_sha256'] == sha(HERE/'protocol.json')
    report = read(res/'run.json'); tags = {s['tag'] for s in specs(P['data'])}
    assert report['status'] == 'complete' and report['checkpoint_sha256'] == CHECKPOINT and report['protocol_sha256'] == manifest['protocol_sha256']
    assert report['manifest_sha256'] == sha(data/'manifest.json') and {r['tag'] for r in report['groups']} == tags
    by_tag = {r['tag']: r for r in report['groups']}
    model, state, _ = load_model(widthstudy); assert report['state_sha256'] == state
    for spec in specs(P['data']):
        tag = spec['tag']; path = res/(tag+'.npz'); side = read(res/(tag+'.json'))
        assert sha(path) == side['output_sha256'] and sha(data/(tag+'.npz')) == side['input_sha256'] == manifest['groups'][tag]['sha256']
        assert by_tag[tag]['output_sha256'] == side['output_sha256'] and by_tag[tag]['sidecar_sha256'] == sha(res/(tag+'.json'))
        assert {k: v for k, v in by_tag[tag].items() if k != 'sidecar_sha256'} == side
        assert side['checkpoint_sha256'] == CHECKPOINT and side['protocol_sha256'] == manifest['protocol_sha256'] and side['state_sha256_before'] == side['state_sha256_after'] == state
        with np.load(path, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
        check_schema(d, len(d['k'])); assert side['array_sha256'] == {k: array_sha(v) for k, v in d.items()}
        l2 = stage_fields(model, d['signals'][:16], 2); l4 = stage_fields(model, d['signals'][:16], 4)
        prefix_check(l2, l4, {k: d[f'network2|{k}'][:16] for k in FIELDS}, {k: d[f'network4|{k}'][:16] for k in FIELDS})
        print('CONFIRM_VERIFY_GROUP', tag, flush=True)
    assert search.state_hash(model) == state; print('CONFIRM_VERIFIED', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=('generate', 'run', 'verify'), required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--widthstudy', type=Path)
    a = ap.parse_args(argv)
    if a.mode == 'generate': generate(a.out); return
    if a.widthstudy is None: ap.error('--widthstudy is required for run/verify')
    (run if a.mode == 'run' else verify)(a.out, a.widthstudy)


if __name__ == '__main__': main()
