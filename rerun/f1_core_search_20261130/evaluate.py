"""Frozen 27-group forward/replay and separate rotating-GPU timing; no training/scoring."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
VARIANTS=('untied_frft','untied_wave','shared_frft','shared_wave'); RATIO=.7797064578041168
FIELDS=('parameters','quality','cardinality','mu','expected'); COMMON=('parameters','cardinality','mu','expected')
INPUTS=('signals','initial','base','valid'); BASELINE_SHA='29693896de1b1cad3a5848385deef81fc0314b0953445aa77145e4b5043c753f'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def verify(hashes):
    assert hashes
    for rel,h in hashes.items():
        p=(ROOT/rel).resolve();p.relative_to(ROOT.resolve());assert not Path(rel).is_absolute() and p.is_file() and sha(p)==h,rel

def source_closure(prepared):
    verify(prepared);result=dict(prepared)
    for name in ('evaluate.py','test_evaluate.py','model.py'):
        p=HERE/name;key=p.relative_to(ROOT).as_posix();h=sha(p);assert key not in result or result[key]==h;result[key]=h
    return result


def qualify(study,variant):
    assert variant in VARIANTS
    prep=read(study/'prepared.json');pf=read(study/'preflight.json');protocol=read(HERE/'protocol.json')
    assert prep['status']=='prepared' and pf['status']=='passed' and pf['prepared_sha256']==sha(study/'prepared.json')
    assert pf['sources']==prep['sources'] and pf['inputs']==prep['inputs'] and pf['baseline_512_outputs_exact'] and pf['baseline_decisions_counts_exact'] and pf['all_40_batch_hashes_exact']
    assert prep['protocol_sha256']==sha(HERE/'protocol.json') and tuple(protocol['variants'])==VARIANTS
    sources=source_closure(prep['sources']);verify(prep['inputs'])
    folder=ROOT/prep['baseline'] if variant=='untied_frft' else study/variant;done=read(folder/'done.json');checkpoint=folder/'model.pth'
    assert done['status']=='complete' and done['checkpoint_sha256']==sha(checkpoint)
    if variant=='untied_frft':
        assert sha(checkpoint)==BASELINE_SHA==prep['baseline_checkpoint_sha256']==protocol['baseline']['checkpoint_sha256'] and done['epoch']==34
        verify({'rerun/ojsp_selected_20261126/'+k:v for k,v in done['sources'].items()})
    else:
        assert done['variant']==variant and done['epoch']==40 and done['updates']==2560 and done['all512_selected_outputs_replayed']
        assert done['sources']==prep['sources'] and done['prepared_sha256']==sha(study/'prepared.json') and done['preflight_sha256']==sha(study/'preflight.json')
    identity=dict(sources=sources,protocol_sha256=sha(HERE/'protocol.json'),prepared_sha256=sha(study/'prepared.json'),preflight_sha256=sha(study/'preflight.json'),checkpoint_sha256=sha(checkpoint),training_done_sha256=sha(folder/'done.json'),checkpoint_path=checkpoint.resolve().relative_to(ROOT).as_posix())
    return prep,checkpoint,identity


def expected_groups():
    out={f'snr{s:+d}':500 for s in range(-15,31,5)};out.update({f'count{k}':500 for k in range(2,11)})
    out.update({f'amplitude{v}':1000 for v in ('0.1','0.3','0.5','0.7')});out.update(mixed=1000,froc=500,calibration_noise=4096,test_noise=4096);return out


def reference_groups(reference):
    archive=reference/'compact/predictions/compact_fixed';done=read(archive/'done.json')
    assert done['status']=='complete' and done['checkpoint_sha256']==BASELINE_SHA and done['source_sha256']==sha(ROOT/'rerun/ojsp_selected_20261126/evaluate_compact.py')
    groups=[r for r in done['groups'] if r['kind']=='detection'];expected=expected_groups()
    assert len(groups)==27 and {r['tag']:r['n'] for r in groups}==expected
    paths=sorted((reference/'detection').glob('*.npz'));assert [p.stem for p in paths]==sorted(expected)
    rows={r['tag']:r for r in groups};result=[]
    for p in paths:
        meta=read(p.with_suffix('.json'));r=rows[p.stem];verify(meta['source_sha256'])
        assert meta['status']=='complete' and meta['spec']['tag']==p.stem and meta['spec']['n']==r['n'] and sha(p)==meta['sha256']==r['input_sha256']
        assert sha(archive/'detection'/p.name)==r['output_sha256']
        result.append(dict(tag=p.stem,n=r['n'],input_sha256=sha(p),input_sidecar_sha256=sha(p.with_suffix('.json')),archived_output_sha256=r['output_sha256']))
    return result,sha(archive/'done.json')


def load_inputs(path,prefix='network|'):
    with np.load(path,allow_pickle=False) as z:data={n:z[n if n=='signals' else prefix+n] for n in INPUTS}
    n=len(data['signals']);assert n>0
    for name,shape in zip(INPUTS,((n,128),(n,32,2),(n,32,3),(n,32))):assert data[name].shape==shape and np.isfinite(data[name]).all(),name
    assert np.iscomplexobj(data['signals']) and data['initial'].dtype==data['base'].dtype==np.float32 and data['valid'].dtype==np.bool_ and data['valid'].all()
    return data


def choose(mu,cutoff):
    mu=np.asarray(mu,np.float64);assert mu.ndim==2 and mu.shape[1]==10 and np.isfinite(mu).all() and np.isfinite(cutoff)
    utility=2*mu-RATIO*np.arange(1,11);score=utility.max(1);return np.where(score>cutoff,utility.argmax(1)+1,0),score

def calibration(mu):
    score=choose(mu,0.)[1];assert score.shape==(4096,);tail=int(np.floor(.05*(len(score)+1)));index=len(score)-tail;cut=float(np.sort(score)[index])
    return dict(cutoff=cut,n=len(score),tail=tail,sorted_index=index,calibration_exceedances=int((score>cut).sum()),strict=True)


def validate_outputs(data,n):
    assert set(data)==set(FIELDS)
    for name,shape in zip(FIELDS,((n,10,10,2),(n,10,10,11),(n,11),(n,10),(n,))):
        a=data[name];assert a.shape==shape and np.isfinite(a).all() and a.dtype==(np.float32 if name in FIELDS[:3] else np.float64),name
    assert ((data['quality']>=0)&(data['quality']<=1)).all() and (data['cardinality']>=0).all()
    np.testing.assert_allclose(data['cardinality'].sum(-1),1.,atol=2e-7,rtol=2e-7)
    assert (data['quality'][...,0]==0).all() and (data['quality'][:,np.triu(np.ones((10,10),bool),1)]==0).all()
    assert (np.abs(data['parameters'][...,0])<=32).all() and (np.abs(data['parameters'][...,1])<=68).all()
    assert (data['mu']>=0).all() and (data['expected']>=0).all() and (data['expected']<=10+1e-6).all()

def exact(actual,expected,names=FIELDS,prefix=''):
    for name in names:
        a,b=actual[name],expected[prefix+name];assert a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b) and a.tobytes()==b.tobytes(),name


def runtime(study):
    import platform, scipy, torch, tqdm
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'] and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    actual=dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,tqdm=tqdm.__version__,device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),tf32_matmul=False,tf32_cudnn=False,threads=2)
    expected=read(study/'preflight.json')['runtime'];assert all(actual[k]==expected[k] for k in actual if k!='gpu'),('Runtime changed since preflight',actual,expected)
    return actual

def state_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def load_model(variant,checkpoint,prep):
    import torch
    sys.path.insert(0,str(ROOT));from rerun.f1_core_search_20261130.model import CoreChirpSet
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);model=CoreChirpSet(variant);model.load_state_dict(ck['model'],strict=True)
    for name,value in model.state_dict().items():assert torch.equal(value,ck['model'][name]),name
    model=model.cuda().eval();count=sum(p.numel() for p in model.parameters());assert count==prep['parameters'][variant]
    return model,dict(parameters=count,unique_stage_blocks=len(model.wave),frft_transform_calls_per_forward=9 if model.use_frft else 0,state_sha256=state_hash(model))

def tensors(data,ids):
    import torch
    return [torch.as_tensor(data[n][ids],device='cuda',dtype=torch.complex64 if n=='signals' else None) for n in INPUTS]

def final_arrays(output):
    from count_branch_decision import moments
    assert len(output)==4
    p,q,logits=output[-1];result=dict(zip(FIELDS[:3],(p.detach().cpu().numpy(),q.detach().cpu().numpy(),logits.softmax(-1).detach().cpu().numpy())))
    result['mu'],result['expected']=moments(result['quality'],result['cardinality']);return result

def predict(model,data):
    import torch
    collected=[]
    with torch.no_grad():
        for first in range(0,len(data['signals']),16):collected.append(final_arrays(model(*tensors(data,slice(first,first+16)))))
    result={n:np.concatenate([r[n] for r in collected]) for n in FIELDS};validate_outputs(result,len(data['signals']));return result


def run(study,reference,variant,replay=False):
    prep,checkpoint,identity=qualify(study,variant);groups,reference_sha=reference_groups(reference);identity['reference_done_sha256']=reference_sha
    out=study/'evaluation'/variant;done=read(out/'done.json') if replay else None
    if replay:assert done['status']=='complete' and done['identity']==identity and not (out/'replay.json').exists()
    else:out.mkdir(parents=True,exist_ok=False);(out/'detection').mkdir()
    env=runtime(study);model,actual=load_model(variant,checkpoint,prep);before=state_hash(model);rows=[];cal=None;started=time.monotonic()
    for row in groups:
        path=reference/'detection'/(row['tag']+'.npz');data=load_inputs(path);assert len(data['signals'])==row['n'];result=predict(model,data);dest=out/'detection'/path.name
        if variant=='untied_frft':
            with np.load(reference/'compact/predictions/compact_fixed/detection'/path.name,allow_pickle=False) as z:exact(result,z,COMMON,'network|')
        row=dict(row,identity=identity,baseline_archive_common_exact=variant=='untied_frft')
        if replay:
            stored=read(dest.with_suffix('.json'));assert stored['identity']==identity and stored['output_sha256']==sha(dest)
            with np.load(dest,allow_pickle=False) as z:exact(result,z)
            assert all(stored[k]==v for k,v in row.items());row=stored
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**result)
            row.update(status='complete',output_sha256=sha(dest));dump(dest.with_suffix('.json'),row)
        if row['tag']=='calibration_noise':cal=calibration(result['mu'])
        rows.append(row);print('F1_CORE_'+('REPLAY' if replay else 'EVALUATE'),variant,row['tag'],row['n'],flush=True)
    after=state_hash(model);assert before==after and len(rows)==27 and cal is not None
    assert qualify(study,variant)[2]=={k:v for k,v in identity.items() if k!='reference_done_sha256'} and reference_groups(reference)==(groups,reference_sha)
    report=dict(status='passed' if replay else 'complete',variant=variant,groups=rows,identity=identity,actual_model=actual,ratio=RATIO,calibration=cal,state_sha256_before=before,state_sha256_after=after,runtime=env,seconds=time.monotonic()-started,baseline_archive_all_common_exact=variant=='untied_frft',fresh_forward_records=sum(r['n'] for r in rows),batch_size=16)
    if replay:
        assert rows==done['groups'] and cal==done['calibration'] and actual==done['actual_model'];report.update(all27_exact=True,done_sha256=sha(out/'done.json'))
    dump(out/('replay.json' if replay else 'done.json'),report)


def idle_snapshot():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    own=os.environ['CUDA_VISIBLE_DEVICES'];rows=[line.strip() for line in text.splitlines() if line.strip()]
    assert all(int(line.split(',')[1])==os.getpid() for line in rows if line.split(',')[0].strip()==own),'GPU is not idle/exclusive'
    return dict(gpu=own,pid=os.getpid(),compute_apps=rows)


def timing(study,reference):
    import torch
    assert not (study/'timing.json').exists();models={};identities={};actual={};cutoffs={};groups,refsha=reference_groups(reference)
    for variant in VARIANTS:
        prep,checkpoint,identity=qualify(study,variant);identity['reference_done_sha256']=refsha;folder=study/'evaluation'/variant;done=read(folder/'done.json');rep=read(folder/'replay.json')
        assert done['identity']==rep['identity']==identity and done['status']=='complete' and rep['status']=='passed' and rep['all27_exact'] and rep['done_sha256']==sha(folder/'done.json') and rep['groups']==done['groups']
        assert len(done['groups'])==27 and [{k:r[k] for k in groups[0]} for r in done['groups']]==groups
        for row in done['groups']:
            p=folder/'detection'/(row['tag']+'.npz');assert sha(p)==row['output_sha256'] and read(p.with_suffix('.json'))==row
        with np.load(folder/'detection/calibration_noise.npz',allow_pickle=False) as z:cal=calibration(z['mu'])
        assert cal==done['calibration'];identities[variant]=dict(identity=identity,done_sha256=sha(folder/'done.json'),replay_sha256=sha(folder/'replay.json'));cutoffs[variant]=cal['cutoff']
    validation=ROOT/prep['data']/'validation_queries.npz';data={n:v[:128] for n,v in load_inputs(validation,prefix='').items()};assert len(data['signals'])==128
    env=runtime(study);idle_before=idle_snapshot()
    for variant in VARIANTS:models[variant],actual[variant]=load_model(variant,ROOT/identities[variant]['identity']['checkpoint_path'],prep)
    from frft_set_model import observation_queries
    cached={batch:[tensors(data,slice(i,i+batch)) for i in range(0,128,batch)] for batch in (1,16)};results={v:{} for v in VARIANTS};checks=[]
    def execute(variant,batch,index,mode):
        if mode=='core':return models[variant](*cached[batch][index])
        x=torch.as_tensor(data['signals'][index*batch:(index+1)*batch],device='cuda',dtype=torch.complex64)
        result=final_arrays(models[variant](x,*observation_queries(x)));choice,_=choose(result['mu'],cutoffs[variant])
        return [result['parameters'][i,k-1,:k].copy() if k else np.empty((0,2),np.float32) for i,k in enumerate(choice)]
    with torch.no_grad():
        for batch in (1,16):
            for mode in ('core','end_to_end'):
                samples={v:[] for v in VARIANTS};memory={v:[] for v in VARIANTS}
                for repeat in range(220):
                    if repeat%20==0:checks.append(idle_snapshot())
                    index=repeat%len(cached[batch])
                    for j in range(4):
                        v=VARIANTS[(repeat+j)%4];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();allocated=torch.cuda.memory_allocated();reserved=torch.cuda.memory_reserved();start=time.perf_counter()
                        execute(v,batch,index,mode);torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-start)/batch
                        if repeat>=20:samples[v].append(elapsed);memory[v].append((torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),torch.cuda.max_memory_allocated()-allocated,torch.cuda.max_memory_reserved()-reserved))
                for v in VARIANTS:
                    results[v][f'{mode}_batch{batch}']=dict(ms_per_record=samples[v],mean_ms=float(np.mean(samples[v])),median_ms=float(np.median(samples[v])),peak_allocated_reserved_increment_bytes=np.max(memory[v],axis=0).tolist(),measured_batches=200,measured_records=200*batch)
                print('F1_CORE_TIMING',mode,batch,flush=True)
    for v in VARIANTS:assert state_hash(models[v])==actual[v]['state_sha256'] and qualify(study,v)[2]=={k:x for k,x in identities[v]['identity'].items() if k!='reference_done_sha256'}
    assert reference_groups(reference)==(groups,refsha)
    dump(study/'timing.json',dict(status='complete',identities=identities,actual_models=actual,results=results,runtime=env,validation_sha256=sha(validation),validation_indices=list(range(128)),warmup_batches=20,measured_batches=200,rotating_model_order=True,idle_before=idle_before,idle_checks=checks,idle_after=idle_snapshot(),core_scope='Cached GPU inputs; four model updates; no H2D/D2H or decision.',end_to_end_scope='CPU rawIQ H2D, fresh 32 observation queries, model, D2H parameters/quality/cardinality, float64 moments, own fixed-calibration strict count/readout.',memory_columns=['peak_allocated','peak_reserved','increment_allocated','increment_reserved'],memory_scope='Absolute peaks include four resident models/cached inputs; increments measured above each call.',interpretation='Same-device isolated candidate cost; no cross-device or baseline speed claim.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('evaluate','replay','timing'),required=True);ap.add_argument('--outstudy',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--variant',choices=(*VARIANTS,'all'));a=ap.parse_args()
    if a.mode=='timing':assert a.variant in (None,'all');timing(a.outstudy,a.reference)
    else:assert a.variant in VARIANTS;run(a.outstudy,a.reference,a.variant,a.mode=='replay')
