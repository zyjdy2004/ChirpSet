"""Three full fixed-physics widths: fresh paired evaluation/replay and isolated timing."""
from pathlib import Path
import argparse, sys, time
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT))
from rerun.f1_core_search_20261130 import evaluate as old
from rerun.f1_core_controls_20261130 import evaluate as controls
VARIANTS=('ff192','ff96','ff48'); PARAMS=dict(zip(VARIANTS,(93814,75286,66022))); WIDTHS=dict(zip(VARIANTS,(192,96,48)))
BASELINE_SHA='0da29963cc3d9433365f28062e42dcfa3e6a8e8a9f733d1f98af40adeb920eda'
sha,read,dump,verify=old.sha,old.read,old.dump,old.verify
FIELDS,INPUTS,RATIO=old.FIELDS,old.INPUTS,old.RATIO
load_inputs,final_arrays,predict,validate_outputs=old.load_inputs,old.final_arrays,old.predict,old.validate_outputs
choose,calibration,exact=old.choose,old.calibration,old.exact
reference_groups,expected_groups,state_hash,tensors,idle_snapshot=old.reference_groups,old.expected_groups,old.state_hash,old.tensors,old.idle_snapshot


def source_closure(prepared):
    verify(prepared); result=dict(prepared)
    for p in (Path(old.__file__),Path(controls.__file__),*(HERE/n for n in ('protocol.json','model.py','test_model.py','run.py','test_run.py'))):
        assert prepared[p.relative_to(ROOT).as_posix()]==sha(p)
    for name in ('evaluate.py','test_evaluate.py'):
        p=HERE/name; key=p.relative_to(ROOT).as_posix(); h=sha(p); assert key not in result or result[key]==h; result[key]=h
    return result


def qualify(study,variant):
    assert variant in VARIANTS
    prep=read(study/'prepared.json'); pf=read(study/'preflight.json'); protocol=read(HERE/'protocol.json')
    assert prep['status']=='prepared' and pf['status']=='passed' and pf['prepared_sha256']==sha(study/'prepared.json')
    assert pf['sources']==prep['sources'] and pf['inputs']==prep['inputs'] and pf['optimizer_steps']==0
    assert all(pf[k] for k in ('initial_baseline_outputs_exact','all512_baseline_outputs_exact','baseline_decisions_counts_exact','all40_batch_hashes_exact','all_variants_physical_outputs_exact_on_sample'))
    assert pf['initial_sample_n']==8 and set(pf['variants'])==set(VARIANTS)
    for v in VARIANTS:
        row=pf['variants'][v]; assert row['parameters']==PARAMS[v] and row['width']==WIDTHS[v] and row['all_gradients_finite'] and row['all4_stage_positions_exact']
        assert row['initial_state_sha256'] and len(row['retained'])==40 and all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef') for h in row['retained'].values())
    assert pf['variants'][VARIANTS[0]]['initial_state_sha256']==protocol['parent']['initial_state_sha256']
    assert prep['protocol_sha256']==sha(HERE/'protocol.json') and tuple(prep['variants'])==tuple(protocol['variants'])==VARIANTS and prep['parameters']==protocol['parameters']==PARAMS and tuple(prep['new_variants'])==tuple(protocol['new_training_variants'])==VARIANTS[1:]
    assert prep['widths']==protocol['widths']==WIDTHS
    sources=source_closure(prep['sources']); verify(prep['inputs']); previous,baseline,parent_id=controls.qualify(ROOT/prep['parent'],'fixed')
    assert prep['data']==previous['data'] and prep['parent_checkpoint_sha256']==parent_id['checkpoint_sha256']==protocol['parent']['checkpoint_sha256']==BASELINE_SHA
    for key in ('protocol_sha256','prepared_sha256','preflight_sha256'):assert parent_id[key]==protocol['parent'][key]
    assert sources['rerun/f1_core_controls_20261130/model.py']==protocol['parent']['model_source_sha256']
    checkpoint=baseline if variant==VARIANTS[0] else study/variant/'model.pth'; folder=checkpoint.parent; done=read(folder/'done.json')
    assert done['status']=='complete' and done['variant']==('fixed' if variant==VARIANTS[0] else variant) and done['epoch']==40 and done['updates']==2560 and done['all512_selected_outputs_replayed']
    assert done['checkpoint_sha256']==sha(checkpoint) and done['parameters']==PARAMS[variant] and 1<=done['selected_epoch']<=40
    if variant==VARIANTS[0]:assert done['selected_epoch']==protocol['parent']['selected_epoch']==36
    else:assert done['sources']==prep['sources'] and done['prepared_sha256']==sha(study/'prepared.json') and done['preflight_sha256']==sha(study/'preflight.json') and done['all512_parameters_parent_exact'] and done['width']==WIDTHS[variant]
    identity=dict(sources=sources,protocol_sha256=sha(HERE/'protocol.json'),prepared_sha256=sha(study/'prepared.json'),preflight_sha256=sha(study/'preflight.json'),checkpoint_sha256=sha(checkpoint),training_done_sha256=sha(folder/'done.json'),checkpoint_path=checkpoint.resolve().relative_to(ROOT).as_posix())
    return prep,checkpoint,identity


def runtime(study):
    actual=old.runtime(study); prep=read(study/'prepared.json')
    for folder in (study,ROOT/prep['parent']):
        expected=read(folder/'preflight.json')['runtime']; assert {k:v for k,v in actual.items() if k!='gpu'}=={k:v for k,v in expected.items() if k!='gpu'},('Runtime changed',actual,expected)
    return actual


def load_model(variant,checkpoint,prep):
    import torch
    from rerun.f1_core_width_20261130.model import WidthCore
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False); done=read(checkpoint.parent/'done.json')
    assert ck['variant']==('fixed' if variant==VARIANTS[0] else variant) and ck['epoch']==done['selected_epoch'] and ck['validation_loss']==done['validation_loss']
    model=WidthCore(variant); model.load_state_dict(ck['model'],strict=True); assert tuple(model.state_dict())==tuple(ck['model'])
    for name,value in model.state_dict().items():assert torch.equal(value,ck['model'][name]),name
    model=model.cuda().eval(); parameters=list(model.parameters()); count=sum(p.numel() for p in parameters)
    assert count==prep['parameters'][variant]==PARAMS[variant] and len(parameters)==len({id(p) for p in parameters})==len(model.state_dict())==40
    assert not model.use_frft and not hasattr(model,'frft') and model.stages==4 and model.share_stage
    assert all(len(getattr(model,k))==1 for k in ('wave','interaction','profile_control','shared_damping','quality','cardinality'))
    ff=model.interaction[0].ff; assert len(ff)==4 and isinstance(ff[0],torch.nn.LayerNorm) and isinstance(ff[1],torch.nn.Linear) and isinstance(ff[2],torch.nn.GELU) and isinstance(ff[3],torch.nn.Linear)
    width=ff[1].weight.shape[0]; assert width==prep['widths'][variant]==WIDTHS[variant] and tuple(ff[0].normalized_shape)==(96,)
    assert tuple(ff[1].weight.shape)==(width,96) and tuple(ff[1].bias.shape)==(width,) and tuple(ff[3].weight.shape)==(96,width) and tuple(ff[3].bias.shape)==(96,)
    assert (ff[1].in_features,ff[1].out_features,ff[3].in_features,ff[3].out_features)==(96,width,width,96)
    condition_count=sum(p.numel() for p in model.condition.parameters()); assert condition_count==9696
    assert not any(p.numel() for name in ('profile_control','shared_damping') for p in getattr(model,name)[0].parameters())
    return model,dict(parameters=count,parameter_tensors=len(parameters),ff_width=width,hidden_width=96,condition_parameters=condition_count,unique_stage_blocks=1,scoring_stages=4,frft_transform_calls_per_forward=0,state_sha256=state_hash(model))


def audited_call(model,call,batches):
    counts=dict.fromkeys(('interaction','quality','cardinality','wave','condition'),0); hooks=[]
    def hook(name):
        def increment(*args):counts[name]+=1
        return increment
    try:
        for name in counts:hooks.append((getattr(model,name) if name=='condition' else getattr(model,name)[0]).register_forward_hook(hook(name)))
        result=call()
    finally:
        for handle in hooks:handle.remove()
    assert counts=={k:batches*(8 if k=='wave' else 4) for k in counts},counts
    return result


def verify_rows(folder,rows,identity,groups):
    hashes=controls.verify_rows(folder,rows,identity,groups)
    for row in rows:
        assert row['parent_parameters_exact'] and row['baseline_parent_all5_exact']==(folder.name==VARIANTS[0])
        assert row['state_sha256_before']==row['state_sha256_after'] and row['parent_output_sha256'] and row['parent_sidecar_sha256']
    return hashes


def saved_report(folder,identity,groups,replayed=True):
    done,hashes=controls.saved_report(folder,identity,groups,replayed); verify_rows(folder,done['groups'],identity,groups)
    assert done['variant']==folder.name and done['parent_parameters_exact'] and done['baseline_parent_all5_exact']==(folder.name==VARIANTS[0])
    assert done['full_four_scoring_stages'] and all(r['state_sha256_before']==done['actual_model']['state_sha256'] for r in done['groups'])
    actual=done['actual_model']; assert actual['parameters']==PARAMS[folder.name] and actual['ff_width']==WIDTHS[folder.name] and actual['parameter_tensors']==40 and actual['hidden_width']==96 and actual['condition_parameters']==9696
    assert actual['unique_stage_blocks']==1 and actual['scoring_stages']==4 and actual['frft_transform_calls_per_forward']==0
    if replayed:
        rep=read(folder/'replay.json')
        for key in ('parent_parameters_exact','baseline_parent_all5_exact','full_four_scoring_stages'):assert rep[key]==done[key]
    return done,hashes


def context(study,reference,variant):
    prep,checkpoint,identity=qualify(study,variant); groups,refsha=reference_groups(reference)
    _,_,parent_id=controls.qualify(ROOT/prep['parent'],'fixed'); parent_id.update(reference_done_sha256=refsha,parent_evaluation_done_sha256=None,parent_evaluation_replay_sha256=None)
    done,parent=controls.saved_report(ROOT/prep['parent']/'evaluation/fixed',parent_id,groups)
    assert done['variant']=='fixed' and done['actual_model']['parameters']==93814
    identity.update(reference_done_sha256=refsha,parent_identity=parent_id,parent_evaluation_done_sha256=parent['done_sha256'],parent_evaluation_replay_sha256=parent['replay_sha256'])
    return prep,checkpoint,identity,groups,parent


def parent_exact(result,parent_path,variant):
    with np.load(parent_path,allow_pickle=False) as z:exact(result,z,FIELDS if variant==VARIANTS[0] else ('parameters',))


def run(study,reference,variant,replay=False):
    prep,checkpoint,identity,groups,parent=context(study,reference,variant); out=study/'evaluation'/variant
    if replay:
        assert not (out/'replay.json').exists(); done,snapshot=saved_report(out,identity,groups,False)
    else:out.mkdir(parents=True,exist_ok=False); (out/'detection').mkdir()
    env=runtime(study); model,actual=load_model(variant,checkpoint,prep); before=state_hash(model); rows=[]; cal=None; started=time.monotonic()
    for group in groups:
        path=reference/'detection'/(group['tag']+'.npz'); data=load_inputs(path); assert len(data['signals'])==group['n']; start=state_hash(model)
        result=audited_call(model,lambda:predict(model,data),(group['n']+15)//16); end=state_hash(model); assert before==start==end; dest=out/'detection'/path.name
        parent_exact(result,ROOT/prep['parent']/'evaluation/fixed/detection'/path.name,variant)
        row=dict(group,identity=identity,parent_parameters_exact=True,baseline_parent_all5_exact=variant==VARIANTS[0],state_sha256_before=start,state_sha256_after=end,**parent['groups'][group['tag']])
        if replay:
            stored=read(dest.with_suffix('.json')); assert all(stored[k]==v for k,v in row.items()) and stored['output_sha256']==sha(dest)
            with np.load(dest,allow_pickle=False) as z:exact(result,z)
            row=stored
        else:
            with dest.open('xb') as f:np.savez_compressed(f,**result)
            row.update(status='complete',output_sha256=sha(dest)); dump(dest.with_suffix('.json'),row)
        if row['tag']=='calibration_noise':cal=calibration(result['mu'])
        rows.append(row); print('CORE_WIDTH_'+('REPLAY' if replay else 'EVAL'),variant,row['tag'],row['n'],flush=True)
    after=state_hash(model); assert before==after and cal is not None
    assert context(study,reference,variant)==(prep,checkpoint,identity,groups,parent); verify_rows(out,rows,identity,groups)
    report=dict(status='passed' if replay else 'complete',variant=variant,groups=rows,identity=identity,actual_model=actual,ratio=RATIO,calibration=cal,state_sha256_before=before,state_sha256_after=after,runtime=env,seconds=time.monotonic()-started,parent_parameters_exact=True,baseline_parent_all5_exact=variant==VARIANTS[0],full_four_scoring_stages=True,fresh_forward_records=sum(r['n'] for r in rows),batch_size=16)
    if replay:
        assert saved_report(out,identity,groups,False)==(done,snapshot) and rows==done['groups'] and cal==done['calibration'] and actual==done['actual_model']
        report.update(all27_exact=True,done_sha256=snapshot['done_sha256'])
    dump(out/('replay.json' if replay else 'done.json'),report)


def physics_crosschecks(models,cached,data):
    import torch
    from frft_set_model import observation_queries
    checks=[]
    for batch in (1,16):
        for index,args in enumerate(cached[batch][:1]):
            x=torch.as_tensor(data['signals'][index*batch:(index+1)*batch],device='cuda',dtype=torch.complex64)
            for mode,inputs in (('core',args),('end_to_end',[x,*observation_queries(x)])):
                expected=None
                for variant in VARIANTS:
                    output=audited_call(models[variant],lambda:models[variant](*inputs),1); assert len(output)==4
                    positions=[dict(parameters=row[0].detach().cpu().numpy()) for row in output]
                    if expected is None:expected=positions
                    else:
                        for actual,parent in zip(positions,expected):exact(actual,parent,('parameters',))
                checks.append(dict(batch=batch,index=index,mode=mode,all_four_stage_parameters_exact=True,full_four_scoring_stages=True))
    return checks


def timing(study,reference):
    assert not (study/'timing.json').exists(); contexts={}; identities={}; models={}; actual={}; cutoffs={}; snapshots={}
    for variant in VARIANTS:
        contexts[variant]=context(study,reference,variant); prep,checkpoint,identity,groups,_=contexts[variant]; folder=study/'evaluation'/variant
        done,snapshots[variant]=saved_report(folder,identity,groups)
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
        physics=physics_crosschecks(models,cached,data)
        for batch in (1,16):
            for mode in ('core','end_to_end'):
                samples={v:[] for v in VARIANTS}; memory={v:[] for v in VARIANTS}
                for repeat in range(220):
                    if repeat%20==0:checks.append(idle_snapshot())
                    index=repeat%len(cached[batch])
                    for j in range(3):
                        v=VARIANTS[(repeat+j)%3]; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); allocated=torch.cuda.memory_allocated(); reserved=torch.cuda.memory_reserved(); start=time.perf_counter()
                        execute(v,batch,index,mode); torch.cuda.synchronize(); elapsed=1000*(time.perf_counter()-start)/batch
                        if repeat>=20:samples[v].append(elapsed); memory[v].append((torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),torch.cuda.max_memory_allocated()-allocated,torch.cuda.max_memory_reserved()-reserved))
                for v in VARIANTS:results[v][f'{mode}_batch{batch}']=dict(ms_per_record=samples[v],mean_ms=float(np.mean(samples[v])),median_ms=float(np.median(samples[v])),peak_allocated_reserved_increment_bytes=np.max(memory[v],axis=0).tolist(),measured_batches=200,measured_records=200*batch)
                print('CORE_WIDTH_TIMING',mode,batch,flush=True)
    for v in VARIANTS:
        assert state_hash(models[v])==actual[v]['state_sha256'] and context(study,reference,v)==contexts[v]
        assert saved_report(study/'evaluation'/v,contexts[v][2],contexts[v][3])[1]==snapshots[v]
    assert len(checks)==44
    dump(study/'timing.json',dict(status='complete',identities=identities,actual_models=actual,results=results,runtime=env,validation_sha256=sha(validation),validation_indices=list(range(128)),warmup_batches=20,measured_batches=200,rotating_model_order=True,physics_crosschecks=physics,idle_before=idle_before,idle_checks=checks,idle_after=idle_snapshot(),core_scope='Cached GPU inputs; full four model scoring/physical updates; no H2D/D2H or decision.',end_to_end_scope='CPU rawIQ H2D, fresh32 observation queries, full four scoring/physical updates, D2H parameters/quality/cardinality, float64 moments, own4096H0 strict cutoff and quality count/readout.',memory_columns=['peak_allocated','peak_reserved','increment_allocated','increment_reserved'],memory_scope='Absolute peaks include three resident models/cached inputs; increments above each call.',interpretation='Same-device isolated three-width costs; retained hidden recurrence/condition and all four stages; no final-only shortcut.'))


def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('eval','replay','timing'),required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--reference',type=Path,required=True); ap.add_argument('--variant',choices=(*VARIANTS,'all'),required=True); a=ap.parse_args(argv)
    if a.mode=='timing':assert a.variant=='all'; timing(a.out,a.reference)
    else:
        for variant in VARIANTS if a.variant=='all' else (a.variant,):run(a.out,a.reference,variant,a.mode=='replay')


if __name__=='__main__':main()
