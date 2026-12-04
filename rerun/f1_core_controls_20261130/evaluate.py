"""Fresh two-core prediction/replay and isolated timing; no truth or modal decisions."""
from pathlib import Path
import argparse, sys, time
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT))
from rerun.f1_core_search_20261130 import evaluate as old
VARIANTS=('learned','fixed'); PARAMS=dict(learned=94105,fixed=93814)
sha,read,dump,verify=old.sha,old.read,old.dump,old.verify
FIELDS,INPUTS,RATIO=old.FIELDS,old.INPUTS,old.RATIO
load_inputs,final_arrays,predict,validate_outputs=old.load_inputs,old.final_arrays,old.predict,old.validate_outputs
choose,calibration,exact=old.choose,old.calibration,old.exact
reference_groups,expected_groups,state_hash,tensors,idle_snapshot=old.reference_groups,old.expected_groups,old.state_hash,old.tensors,old.idle_snapshot


def source_closure(prepared):
    verify(prepared); result=dict(prepared)
    for p in (Path(old.__file__),HERE/'model.py',HERE/'protocol.json'):
        assert prepared[p.relative_to(ROOT).as_posix()]==sha(p)
    for name in ('evaluate.py','test_evaluate.py'):
        p=HERE/name; key=p.relative_to(ROOT).as_posix(); h=sha(p); assert key not in result or result[key]==h; result[key]=h
    return result


def qualify(study,variant):
    assert variant in VARIANTS
    prep=read(study/'prepared.json'); pf=read(study/'preflight.json'); protocol=read(HERE/'protocol.json')
    assert prep['status']=='prepared' and pf['status']=='passed' and pf['prepared_sha256']==sha(study/'prepared.json')
    assert pf['sources']==prep['sources'] and pf['inputs']==prep['inputs'] and pf['optimizer_steps']==0
    assert all(pf[k] for k in ('all512_learned_outputs_exact','learned_decisions_counts_exact','all40_batch_hashes_exact','initial_outputs_exact','fixed_gradients_finite'))
    assert prep['protocol_sha256']==sha(HERE/'protocol.json') and tuple(prep['models'])==tuple(protocol['models'])==VARIANTS and prep['parameters']==PARAMS
    sources=source_closure(prep['sources']); verify(prep['inputs']); parent=ROOT/prep['parent']; previous,learned,parent_id=old.qualify(parent,'shared_wave')
    assert prep['data']==previous['data'] and prep['parent_checkpoint_sha256']==parent_id['checkpoint_sha256']==protocol['parent']['selected_checkpoint_sha256']
    for key in ('protocol_sha256','prepared_sha256','preflight_sha256'):assert parent_id[key]==protocol['parent'][key]
    assert sources['rerun/f1_core_search_20261130/model.py']==protocol['parent']['model_source_sha256']
    checkpoint=learned if variant=='learned' else study/'fixed/model.pth'; folder=checkpoint.parent; done=read(folder/'done.json')
    assert done['status']=='complete' and done['variant']==('shared_wave' if variant=='learned' else variant) and done['epoch']==40 and done['updates']==2560 and done['all512_selected_outputs_replayed']
    assert done['checkpoint_sha256']==sha(checkpoint) and done['parameters']==PARAMS[variant] and 1<=done['selected_epoch']<=40
    if variant=='learned':assert done['selected_epoch']==40
    else:assert done['sources']==prep['sources'] and done['prepared_sha256']==sha(study/'prepared.json') and done['preflight_sha256']==sha(study/'preflight.json')
    identity=dict(sources=sources,protocol_sha256=sha(HERE/'protocol.json'),prepared_sha256=sha(study/'prepared.json'),preflight_sha256=sha(study/'preflight.json'),checkpoint_sha256=sha(checkpoint),training_done_sha256=sha(folder/'done.json'),checkpoint_path=checkpoint.resolve().relative_to(ROOT).as_posix())
    return prep,checkpoint,identity


def runtime(study):
    actual=old.runtime(study); prep=read(study/'prepared.json'); expected=read(ROOT/prep['parent']/'preflight.json')['runtime']
    assert all(actual[k]==expected[k] for k in actual if k!='gpu'),('Parent runtime changed',actual,expected)
    return actual


def load_model(variant,checkpoint,prep):
    import torch
    from rerun.f1_core_controls_20261130.model import SharedControlCore
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False); done=read(checkpoint.parent/'done.json')
    assert ck['variant']==('shared_wave' if variant=='learned' else variant) and ck['epoch']==done['selected_epoch'] and ck['validation_loss']==done['validation_loss']
    model=SharedControlCore(variant); model.load_state_dict(ck['model'],strict=True)
    for name,value in model.state_dict().items():assert torch.equal(value,ck['model'][name]),name
    model=model.cuda().eval(); count=sum(p.numel() for p in model.parameters()); assert count==prep['parameters'][variant]==PARAMS[variant]
    assert not model.use_frft and not hasattr(model,'frft') and model.stages==4 and model.share_stage and len(model.wave)==1
    return model,dict(parameters=count,unique_stage_blocks=1,frft_transform_calls_per_forward=0,state_sha256=state_hash(model))


def verify_rows(folder,rows,identity,groups):
    assert len(rows)==len(groups)==27 and sum(r['n'] for r in rows)==23192
    assert [{k:r[k] for k in groups[0]} for r in rows]==groups
    hashes={}
    for row in rows:
        path=folder/'detection'/(row['tag']+'.npz'); meta=path.with_suffix('.json')
        assert row['status']=='complete' and row['identity']==identity and sha(path)==row['output_sha256'] and read(meta)==row
        hashes[row['tag']]=dict(parent_output_sha256=row['output_sha256'],parent_sidecar_sha256=sha(meta))
    return hashes


def saved_report(folder,identity,groups,replayed=True):
    done=read(folder/'done.json'); hashes=dict(done_sha256=sha(folder/'done.json'))
    assert done['status']=='complete' and done['identity']==identity and done['ratio']==RATIO and done['batch_size']==16 and done['fresh_forward_records']==23192
    hashes['groups']=verify_rows(folder,done['groups'],identity,groups)
    assert done['state_sha256_before']==done['state_sha256_after']==done['actual_model']['state_sha256']
    with np.load(folder/'detection/calibration_noise.npz',allow_pickle=False) as z:assert calibration(z['mu'])==done['calibration']
    if replayed:
        rep=read(folder/'replay.json'); hashes['replay_sha256']=sha(folder/'replay.json')
        assert rep['status']=='passed' and rep['all27_exact'] and rep['done_sha256']==hashes['done_sha256'] and rep['identity']==identity
        for key in ('variant','groups','calibration','actual_model','ratio','batch_size','fresh_forward_records'):assert rep[key]==done[key]
        assert rep['state_sha256_before']==rep['state_sha256_after']==done['actual_model']['state_sha256']
    return done,hashes


def parent_snapshot(prep,groups,refsha):
    parent=ROOT/prep['parent']; _,_,identity=old.qualify(parent,'shared_wave'); identity['reference_done_sha256']=refsha
    done,hashes=saved_report(parent/'evaluation/shared_wave',identity,groups)
    assert done['variant']=='shared_wave' and done['actual_model']['parameters']==PARAMS['learned']
    return hashes


def context(study,reference,variant):
    prep,checkpoint,identity=qualify(study,variant); groups,refsha=reference_groups(reference); identity['reference_done_sha256']=refsha
    parent=parent_snapshot(prep,groups,refsha) if variant=='learned' else None
    identity.update(parent_evaluation_done_sha256=parent['done_sha256'] if parent else None,parent_evaluation_replay_sha256=parent['replay_sha256'] if parent else None)
    return prep,checkpoint,identity,groups,parent


def run(study,reference,variant,replay=False):
    prep,checkpoint,identity,groups,parent=context(study,reference,variant); out=study/'evaluation'/variant
    if replay:
        assert not (out/'replay.json').exists(); done,snapshot=saved_report(out,identity,groups,False)
    else:out.mkdir(parents=True,exist_ok=False); (out/'detection').mkdir()
    env=runtime(study); model,actual=load_model(variant,checkpoint,prep); before=state_hash(model); rows=[]; cal=None; started=time.monotonic()
    for group in groups:
        path=reference/'detection'/(group['tag']+'.npz'); data=load_inputs(path); assert len(data['signals'])==group['n']; result=predict(model,data); dest=out/'detection'/path.name
        inherited=parent['groups'][group['tag']] if parent else dict(parent_output_sha256=None,parent_sidecar_sha256=None)
        if parent:
            with np.load(ROOT/prep['parent']/'evaluation/shared_wave/detection'/path.name,allow_pickle=False) as z:exact(result,z)
        row=dict(group,identity=identity,learned_parent_all5_exact=variant=='learned',**inherited)
        if replay:
            stored=read(dest.with_suffix('.json')); assert all(stored[k]==v for k,v in row.items()) and stored['output_sha256']==sha(dest)
            with np.load(dest,allow_pickle=False) as z:exact(result,z)
            row=stored
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**result)
            row.update(status='complete',output_sha256=sha(dest)); dump(dest.with_suffix('.json'),row)
        if row['tag']=='calibration_noise':cal=calibration(result['mu'])
        rows.append(row); print('CORE_CONTROLS_'+('REPLAY' if replay else 'EVAL'),variant,row['tag'],row['n'],flush=True)
    after=state_hash(model); assert before==after and cal is not None
    assert context(study,reference,variant)==(prep,checkpoint,identity,groups,parent); verify_rows(out,rows,identity,groups)
    report=dict(status='passed' if replay else 'complete',variant=variant,groups=rows,identity=identity,actual_model=actual,ratio=RATIO,calibration=cal,state_sha256_before=before,state_sha256_after=after,runtime=env,seconds=time.monotonic()-started,learned_parent_all5_exact=variant=='learned',fresh_forward_records=sum(r['n'] for r in rows),batch_size=16)
    if replay:
        assert saved_report(out,identity,groups,False)==(done,snapshot) and rows==done['groups'] and cal==done['calibration'] and actual==done['actual_model']
        report.update(all27_exact=True,done_sha256=snapshot['done_sha256'])
    dump(out/('replay.json' if replay else 'done.json'),report)


def timing(study,reference):
    assert not (study/'timing.json').exists(); contexts={}; identities={}; models={}; actual={}; cutoffs={}; snapshots={}
    for variant in VARIANTS:
        contexts[variant]=context(study,reference,variant); prep,checkpoint,identity,groups,_=contexts[variant]; folder=study/'evaluation'/variant
        done,snapshots[variant]=saved_report(folder,identity,groups); assert done['variant']==variant and done['learned_parent_all5_exact']==(variant=='learned')
        identities[variant]=dict(identity=identity,done_sha256=snapshots[variant]['done_sha256'],replay_sha256=snapshots[variant]['replay_sha256']); cutoffs[variant]=done['calibration']['cutoff']
    validation=ROOT/prep['data']/'validation_queries.npz'; data={n:v[:128] for n,v in load_inputs(validation,prefix='').items()}; assert len(data['signals'])==128
    env=runtime(study); idle_before=idle_snapshot()
    import torch
    for variant in VARIANTS:models[variant],actual[variant]=load_model(variant,contexts[variant][1],contexts[variant][0])
    from frft_set_model import observation_queries
    cached={batch:[tensors(data,slice(i,i+batch)) for i in range(0,128,batch)] for batch in (1,16)}; results={v:{} for v in VARIANTS}; checks=[]
    def execute(variant,batch,index,mode):
        if mode=='core':return models[variant](*cached[batch][index])
        x=torch.as_tensor(data['signals'][index*batch:(index+1)*batch],device='cuda',dtype=torch.complex64)
        result=final_arrays(models[variant](x,*observation_queries(x))); choice,_=choose(result['mu'],cutoffs[variant])
        return [result['parameters'][i,k-1,:k].copy() if k else np.empty((0,2),np.float32) for i,k in enumerate(choice)]
    with torch.no_grad():
        for batch in (1,16):
            for mode in ('core','end_to_end'):
                samples={v:[] for v in VARIANTS}; memory={v:[] for v in VARIANTS}
                for repeat in range(220):
                    if repeat%20==0:checks.append(idle_snapshot())
                    index=repeat%len(cached[batch])
                    for j in range(2):
                        v=VARIANTS[(repeat+j)%2]; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); allocated=torch.cuda.memory_allocated(); reserved=torch.cuda.memory_reserved(); start=time.perf_counter()
                        execute(v,batch,index,mode); torch.cuda.synchronize(); elapsed=1000*(time.perf_counter()-start)/batch
                        if repeat>=20:samples[v].append(elapsed); memory[v].append((torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),torch.cuda.max_memory_allocated()-allocated,torch.cuda.max_memory_reserved()-reserved))
                for v in VARIANTS:results[v][f'{mode}_batch{batch}']=dict(ms_per_record=samples[v],mean_ms=float(np.mean(samples[v])),median_ms=float(np.median(samples[v])),peak_allocated_reserved_increment_bytes=np.max(memory[v],axis=0).tolist(),measured_batches=200,measured_records=200*batch)
                print('CORE_CONTROLS_TIMING',mode,batch,flush=True)
    for v in VARIANTS:
        assert state_hash(models[v])==actual[v]['state_sha256'] and context(study,reference,v)==contexts[v]
        assert saved_report(study/'evaluation'/v,contexts[v][2],contexts[v][3])[1]==snapshots[v]
    dump(study/'timing.json',dict(status='complete',identities=identities,actual_models=actual,results=results,runtime=env,validation_sha256=sha(validation),validation_indices=list(range(128)),warmup_batches=20,measured_batches=200,rotating_model_order=True,idle_before=idle_before,idle_checks=checks,idle_after=idle_snapshot(),core_scope='Cached GPU inputs; four model updates; no H2D/D2H or decision.',end_to_end_scope='CPU raw NumPy IQ H2D, fresh32 observation queries, model, D2H parameters/quality/cardinality, float64 moments, own4096H0 frozen strict cutoff and quality count/readout.',memory_columns=['peak_allocated','peak_reserved','increment_allocated','increment_reserved'],memory_scope='Absolute peaks include two resident models/cached inputs; increments above each call.',interpretation='Same-device isolated two-core costs; no major compression or cross-device speed claim.'))


def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('eval','replay','timing'),required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--reference',type=Path,required=True); ap.add_argument('--variant',choices=(*VARIANTS,'all'),required=True); a=ap.parse_args(argv)
    if a.mode=='timing':assert a.variant=='all'; timing(a.out,a.reference)
    else:
        for variant in VARIANTS if a.variant=='all' else (a.variant,):run(a.out,a.reference,variant,a.mode=='replay')


if __name__=='__main__':main()
