"""Frozen ff48 four-stage inference readouts: F1 per refinement level and its real cost.

One shared forward returns all four stage tuples; level s reads out stage s. No
training, optimizer, data or weight change. Timing sets model.stages=s so the
shared block really executes only s of the four updates. Stage-prefix bit equality
is verified first, so each level's F1 is the F1 of that cheaper early-exit forward.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'rerun/multicomponent_f1'))
from rerun.f1_core_search_20261130 import evaluate as old
from rerun.f1_core_width_20261130 import evaluate as width
LEVELS=('s1','s2','s3','s4'); FIELDS,INPUTS,RATIO=old.FIELDS,old.INPUTS,old.RATIO
PARAMETERS=66022; CHECKPOINT_SHA='0cf50dba450aa9f59a4d68900b1489bb9a8f1a6561e9ef5824b9a1dd6472906e'
sha,read,dump,state_hash=old.sha,old.read,old.dump,old.state_hash
def arm_index(arm):assert arm in LEVELS,arm;return int(arm[1])
def group_keys():return tuple(f'{s}|{f}' for s in LEVELS for f in FIELDS)
def _numpy(t):return t.detach().cpu().numpy()
def stage_arrays(output,level):
    """Exactly old.final_arrays but for output[level-1]; one forward gives all levels."""
    assert type(level) is int and 1<=level<=len(output),level
    from count_branch_decision import moments
    p,q,logits=output[level-1];result=dict(zip(FIELDS[:3],(_numpy(p),_numpy(q),logits.softmax(-1).detach().cpu().numpy())))
    result['mu'],result['expected']=moments(result['quality'],result['cardinality']);return result
def validate_levels(result,n):
    for level in LEVELS:old.validate_outputs({f:result[f'{level}|{f}'] for f in FIELDS},n)
def exact_arrays(a,b,label=''):
    assert a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b) and a.tobytes()==b.tobytes(),label
def exact_level(actual,expected,level):
    for name in FIELDS:exact_arrays(actual[f'{level}|{name}'],expected[name],f'{level}|{name}')
def exact_result(actual,expected):
    for level in LEVELS:exact_level(actual,{name:expected[f'{level}|{name}'] for name in FIELDS},level)
def width_exact(result,path):
    """Gate (a): every s4 field bit-equals the round10 ff48 evaluation cache."""
    with np.load(path,allow_pickle=False) as z:assert set(z.files)==set(FIELDS),z.files;exact_level(result,z,'s4')
def calibrations(result):return {s:old.calibration(result[f'{s}|mu']) for s in LEVELS}

def predict_levels(model,data):
    """ONE forward per batch captures all four stage tuples; no per-level forwards."""
    import torch
    parts={k:[] for k in group_keys()}
    with torch.no_grad():
        for first in range(0,len(data['signals']),16):
            output=model(*old.tensors(data,slice(first,first+16)));assert len(output)==4
            for level in LEVELS:
                part=stage_arrays(output,arm_index(level))
                for name in FIELDS:parts[f'{level}|{name}'].append(part[name])
    result={k:np.concatenate(v) for k,v in parts.items()};validate_levels(result,len(data['signals']));return result

def source_closure(width_id):
    sources=dict(width_id['sources'])
    for p in (HERE/'protocol.json',HERE/'evaluate.py',HERE/'test_evaluate.py'):
        key,h=p.relative_to(ROOT).as_posix(),sha(p);assert key not in sources or sources[key]==h;sources[key]=h
    return sources

def context(study,reference):
    """Bind the frozen width-study ff48 evidence; this study has no prepare stage."""
    width_study=(study.parent/'f1_core_width_20261130').resolve();assert width_study.is_dir()
    prep,checkpoint,width_id=width.qualify(width_study,'ff48');protocol=read(HERE/'protocol.json')
    assert protocol['levels']==list(LEVELS) and protocol['checkpoint']['checkpoint_sha256']==CHECKPOINT_SHA
    assert protocol['checkpoint']['variant']=='ff48' and protocol['checkpoint']['parameters']==PARAMETERS and protocol['checkpoint']['selected_epoch']==40
    assert sha(checkpoint)==CHECKPOINT_SHA==width_id['checkpoint_sha256']
    done=read(checkpoint.parent/'done.json')
    assert done['status']=='complete' and done['variant']=='ff48' and done['epoch']==40
    assert done['updates']==2560 and done['all512_selected_outputs_replayed'] and done['parameters']==PARAMETERS
    wfolder=width_study/'evaluation/ff48';wdone=read(wfolder/'done.json');wrows={r['tag']:r for r in wdone['groups']}
    assert wdone['status']=='complete' and wdone['variant']=='ff48' and len(wrows)==27 and wdone['identity']['checkpoint_sha256']==CHECKPOINT_SHA
    groups,refsha=old.reference_groups(reference)
    assert prep['protocol_sha256']==sha(ROOT/'rerun/f1_core_width_20261130/protocol.json'),'width protocol moved'
    identity=dict(sources=source_closure(width_id),protocol_sha256=sha(HERE/'protocol.json'),width_identity=wdone['identity'],width_protocol_sha256=sha(ROOT/'rerun/f1_core_width_20261130/protocol.json'),
                  checkpoint_sha256=sha(checkpoint),training_done_sha256=sha(checkpoint.parent/'done.json'),checkpoint_path=checkpoint.resolve().relative_to(ROOT).as_posix(),
                  reference_done_sha256=refsha,width_evaluation_done_sha256=sha(wfolder/'done.json'),width_evaluation_replay_sha256=sha(wfolder/'replay.json'),parameters=PARAMETERS,variant='ff48')
    return prep,checkpoint,identity,groups,wfolder,wrows

def prefix_equivalence(model,data,sample):
    """Setting model.stages=s must equal the first s tuples of the full forward bit-for-bit."""
    import torch
    args=old.tensors(data,slice(0,8));report=dict(sample=sample,full_forward_stages=4,arms={})
    with torch.no_grad():
        seen=[];handle=model.interaction[0].register_forward_hook(lambda *a:seen.append(1))
        try:model.stages=4;full=model(*args)
        finally:handle.remove()
        assert len(full)==4 and len(seen)==4
        report['arms']['s4']=dict(executed_stages=4,interaction_calls=len(seen),exact_to_full_prefix=True)
        for level in (1,2,3):
            seen=[];handle=model.interaction[0].register_forward_hook(lambda *a:seen.append(1))
            try:model.stages=level;out=model(*args)
            finally:handle.remove()
            assert len(out)==level and len(seen)==level
            for stage,(a,b) in enumerate(zip(out,full),1):
                for index,name in enumerate(FIELDS[:3]):exact_arrays(_numpy(a[index]),_numpy(b[index]),f'stage{stage}:{name}')
            report['arms'][f's{level}']=dict(executed_stages=level,interaction_calls=len(seen),exact_to_full_prefix=True)
        model.stages=4
    report['all_exact']=all(v['exact_to_full_prefix'] for v in report['arms'].values());return report

def done_report(folder,identity,groups,wrows):
    """Validate an existing done.json without requiring replay.json (used by replay)."""
    done=read(folder/'done.json')
    assert done['status']=='complete' and done['variant']=='all' and done['identity']==identity
    assert done['ratio']==RATIO and done['batch_size']==16 and done['fresh_forward_records']==23192
    assert len(done['groups'])==27 and [{k:r[k] for k in groups[0]} for r in done['groups']]==groups
    for row in done['groups']:
        p=folder/'detection'/(row['tag']+'.npz');meta=p.with_suffix('.json')
        assert row['status']=='complete' and sha(p)==row['output_sha256'] and sha(meta)==row['output_sidecar_sha256']
        assert read(meta)=={k:v for k,v in row.items() if k!='output_sidecar_sha256'} and row['identity']==identity
        assert row['s4_width_cache_exact'] and row['s4_width_output_sha256']==wrows[row['tag']]['output_sha256']
        assert row['state_sha256_before']==row['state_sha256_after']=={s:done['actual_model']['state_sha256'] for s in LEVELS}
    with np.load(folder/'detection/calibration_noise.npz',allow_pickle=False) as z:assert calibrations(z)==done['calibration']
    vp=folder.parent/'validation/predictions.npz'
    assert done['validation']['n']==512 and sha(vp)==done['validation']['sha256'] and sha(vp.with_suffix('.json'))==done['validation']['sidecar_sha256']
    return done

def saved_report(folder,identity,groups,wrows):
    done=done_report(folder,identity,groups,wrows);rep=read(folder/'replay.json');dsha=sha(folder/'done.json')
    assert rep['status']=='passed' and rep['all27_exact'] and rep['done_sha256']==dsha
    assert rep['groups']==done['groups'] and rep['identity']==identity and rep['calibration']==done['calibration'] and rep['actual_model']==done['actual_model']
    return done,rep,dict(done_sha256=dsha,replay_sha256=sha(folder/'replay.json'))

def run(study,reference,replay=False):
    prep,checkpoint,identity,groups,wfolder,wrows=context(study,reference);out=study/'evaluation'
    if replay:
        assert not (out/'replay.json').exists();done=done_report(out,identity,groups,wrows)
        rows,cal,pe,vinfo=done['groups'],done['calibration'],done['prefix_equivalence'],done['validation']
    else:study.mkdir(parents=True,exist_ok=True);out.mkdir(exist_ok=False);(out/'detection').mkdir();(study/'validation').mkdir(exist_ok=True);cal=pe=None
    env=width.runtime(study.parent/'f1_core_width_20261130');model,actual=width.load_model('ff48',checkpoint,prep)
    before=state_hash(model);rows=[];started=time.monotonic()
    for index,group in enumerate(groups):
        path=reference/'detection'/(group['tag']+'.npz');data=old.load_inputs(path);assert len(data['signals'])==group['n']
        start=state_hash(model);result=predict_levels(model,data);end=state_hash(model);assert before==start==end
        if index==0:
            fresh=prefix_equivalence(model,data,f'first 8 records of {group["tag"]}');assert state_hash(model)==before
            if replay:assert fresh==pe
            else:pe=fresh
        wpath,wrow=wfolder/'detection'/path.name,wrows[group['tag']];assert sha(wpath)==wrow['output_sha256'];width_exact(result,wpath)
        dest=out/'detection'/path.name;row=dict(group,identity=identity,state_sha256_before={s:start for s in LEVELS},state_sha256_after={s:end for s in LEVELS},s4_width_cache_exact=True,s4_width_output_sha256=wrow['output_sha256'])
        if replay:
            row.update(status='complete',output_sha256=sha(dest));stored=read(dest.with_suffix('.json'));assert stored==row
            with np.load(dest,allow_pickle=False) as z:exact_result(result,z)
            row=dict(stored,output_sidecar_sha256=sha(dest.with_suffix('.json')))
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**result)
            row.update(status='complete',output_sha256=sha(dest));dump(dest.with_suffix('.json'),row);row.update(output_sidecar_sha256=sha(dest.with_suffix('.json')))
        if group['tag']=='calibration_noise':cal=calibrations(result)
        rows.append(row);print('F1_CORE_STAGES_'+('REPLAY' if replay else 'EVAL'),group['tag'],group['n'],flush=True)
    validation=ROOT/prep['data']/'validation_queries.npz';vdata=old.load_inputs(validation,prefix='');assert len(vdata['signals'])==512
    vstart=state_hash(model);vresult=predict_levels(model,vdata);assert state_hash(model)==before
    vpath,vmeta=study/'validation/predictions.npz',study/'validation/predictions.json'
    if replay:
        assert sha(vpath)==vinfo['sha256'] and sha(vmeta)==vinfo['sidecar_sha256'] and vinfo['input_sha256']==sha(validation)
        with np.load(vpath,allow_pickle=False) as z:exact_result(vresult,z)
        vside=read(vmeta);assert vside['n']==512 and vside['identity']==identity and vside['output_sha256']==vinfo['sha256']
    else:
        with vpath.open('xb') as f:np.savez_compressed(f,**vresult)
        dump(vmeta,dict(n=512,input_sha256=sha(validation),output_sha256=sha(vpath),state_sha256_before={s:vstart for s in LEVELS},state_sha256_after={s:state_hash(model) for s in LEVELS},identity=identity))
        vinfo=dict(path='validation/predictions.npz',n=512,sha256=sha(vpath),sidecar_sha256=sha(vmeta),input_sha256=sha(validation))
    after=state_hash(model);assert before==after and set(cal or {})==set(LEVELS) and pe is not None
    check=context(study,reference);assert check[2]==identity and check[3]==groups
    report=dict(status='passed' if replay else 'complete',variant='all',levels=list(LEVELS),groups=rows,identity=identity,
        actual_model=actual,ratio=RATIO,calibration=cal,state_sha256_before=before,state_sha256_after=after,runtime=env,
        seconds=time.monotonic()-started,fresh_forward_records=sum(r['n'] for r in rows),batch_size=16,full_four_stage_forward=True,s4_width_cache_exact=True,prefix_equivalence=pe,validation=vinfo)
    if replay:
        for key in ('variant','levels','identity','actual_model','ratio','calibration','state_sha256_before','state_sha256_after',
                    'fresh_forward_records','batch_size','full_four_stage_forward','s4_width_cache_exact','prefix_equivalence','validation'):assert report[key]==done[key],key
        assert done['groups']==rows;report.update(all27_exact=True,done_sha256=sha(out/'done.json'))
    dump(out/('replay.json' if replay else 'done.json'),report)

def timing(study,reference):
    assert not (study/'timing.json').exists()
    prep,checkpoint,identity,groups,wfolder,wrows=context(study,reference);out=study/'evaluation'
    done,rep,hashes=saved_report(out,identity,groups,wrows);env=width.runtime(study.parent/'f1_core_width_20261130')
    idle_before=old.idle_snapshot();model,actual=width.load_model('ff48',checkpoint,prep);before=state_hash(model)
    validation=ROOT/prep['data']/'validation_queries.npz';data={n:v[:128] for n,v in old.load_inputs(validation,prefix='').items()};assert len(data['signals'])==128
    pe=prefix_equivalence(model,data,'first 8 cached validation records');assert state_hash(model)==before
    import torch
    from frft_set_model import observation_queries
    cached={batch:[old.tensors(data,slice(i,i+batch)) for i in range(0,128,batch)] for batch in (1,16)}
    cutoffs={s:done['calibration'][s]['cutoff'] for s in LEVELS}
    def execute(level,batch,index,mode):
        model.stages=arm_index(level)
        if mode=='core':return model(*cached[batch][index])
        x=torch.as_tensor(data['signals'][index*batch:(index+1)*batch],device='cuda',dtype=torch.complex64)
        result=stage_arrays(model(x,*observation_queries(x)),model.stages);choice,_=old.choose(result['mu'],cutoffs[level])
        return [result['parameters'][i,k-1,:k].copy() if k else np.empty((0,2),np.float32) for i,k in enumerate(choice)]
    stage_execution={};results,checks={},[]
    with torch.no_grad():
        for level in LEVELS:
            row=dict(executed_stages=arm_index(level))
            for batch,index in ((1,0),(16,0)):
                seen=[];handle=model.interaction[0].register_forward_hook(lambda *a:seen.append(1))
                try:execute(level,batch,index,'core')
                finally:handle.remove()
                assert len(seen)==arm_index(level),seen;row[f'core_batch{batch}_interaction_calls']=len(seen)
            stage_execution[level]=row
        assert state_hash(model)==before
        for batch in (1,16):
            for mode in ('core','end_to_end'):
                samples={s:[] for s in LEVELS};memory={s:[] for s in LEVELS}
                for repeat in range(220):
                    if repeat%20==0:checks.append(old.idle_snapshot())
                    index=repeat%len(cached[batch])
                    for j in range(4):
                        level=LEVELS[(repeat+j)%4];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        allocated,reserved=torch.cuda.memory_allocated(),torch.cuda.memory_reserved();start=time.perf_counter()
                        execute(level,batch,index,mode);torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-start)/batch
                        if repeat>=20:
                            samples[level].append(elapsed);memory[level].append((torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),
                                torch.cuda.max_memory_allocated()-allocated,torch.cuda.max_memory_reserved()-reserved))
                for level in LEVELS:
                    results.setdefault(level,{})[f'{mode}_batch{batch}']=dict(ms_per_record=samples[level],mean_ms=float(np.mean(samples[level])),
                        median_ms=float(np.median(samples[level])),peak_allocated_reserved_increment_bytes=np.max(memory[level],axis=0).tolist(),
                        measured_batches=200,measured_records=200*batch)
                print('F1_CORE_STAGES_TIMING',mode,batch,flush=True)
    model.stages=4;assert state_hash(model)==before==actual['state_sha256']
    for level in LEVELS:results[level].update(stage_execution[level])
    assert context(study,reference)[2]==identity and saved_report(out,identity,groups,wrows)[0]==done
    dump(study/'timing.json',dict(status='complete',variant='all',levels=list(LEVELS),full_stages=4,identity=identity,done_sha256=hashes['done_sha256'],
        replay_sha256=hashes['replay_sha256'],actual_model=actual,results=results,runtime=env,validation_sha256=sha(validation),
        validation_indices=list(range(128)),warmup_batches=20,measured_batches=200,rotating_level_order=True,
        stage_execution=stage_execution,prefix_equivalence=pe,idle_before=idle_before,idle_checks=checks,idle_after=old.idle_snapshot(),
        full_four_stage_cost='s4',core_scope='Cached GPU inputs; forward executes only model.stages=s shared blocks; no H2D/D2H or decision.',
        end_to_end_scope='CPU rawIQ H2D, fresh32 observation queries, forward executes s blocks, D2H parameters/quality/cardinality, float64 moments, own level fixed-calibration strict readout.',
        truncation_scope='s1..s3 set model.stages=s, a real early exit; stage-prefix bit equality to the full forward was verified, so level-s F1 is the F1 of this cheaper forward. s4 is full four-stage cost.',
        memory_columns=['peak_allocated','peak_reserved','increment_allocated','increment_reserved'],
        memory_scope='Absolute peaks include one resident model/cached inputs; increments above each call.',
        interpretation='One idle GPU, rotated level order, 20 warmup + 200 measured calls; truncation cuts executed stages and measured cost; no cross-device claim.'))

def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('eval','replay','timing'),required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--variant',choices=(*LEVELS,'all'),default='all');a=ap.parse_args(argv);study,reference=a.out.resolve(),a.reference.resolve()
    if a.mode=='timing':timing(study,reference)
    else:assert a.variant=='all','one shared forward yields all four levels; use --variant all';run(study,reference,a.mode=='replay')

if __name__=='__main__':main()
