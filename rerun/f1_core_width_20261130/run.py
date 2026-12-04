"""Matched feedforward-width subtraction; only two new training runs."""
from pathlib import Path
import argparse,hashlib,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from rerun.f1_core_controls_20261130 import run as previous
from rerun.f1_core_width_20261130.model import WidthCore,VARIANTS,PARAMS,WIDTHS,parent_slice
old=previous.old
sha,read,dump,save_npz,save_torch,state_copy=old.sha,old.read,old.dump,old.save_npz,old.save_torch,old.state_copy
state_hash,batch_data,objective,replay=previous.state_hash,previous.batch_data,previous.objective,previous.replay


def verify(hashes):
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel


def source_hashes(parent):
    sources=read(parent/'prepared.json')['sources'].copy();verify(sources)
    for rel in ('rerun/f1_core_search_20261130/evaluate.py','rerun/f1_core_controls_20261130/evaluate.py'):
        assert rel not in sources or sources[rel]==sha(ROOT/rel);sources[rel]=sha(ROOT/rel)
    for name in ('protocol.json','model.py','test_model.py','run.py','test_run.py'):
        p=HERE/name;sources[p.relative_to(ROOT).as_posix()]=sha(p)
    return sources


def prepare(parent,out):
    assert not out.exists();protocol=read(HERE/'protocol.json');prev=read(parent/'prepared.json');p=protocol['parent']
    assert sha(parent/'prepared.json')==p['prepared_sha256'] and sha(parent/'preflight.json')==p['preflight_sha256'] and prev['protocol_sha256']==p['protocol_sha256'];assert sha(ROOT/'rerun/f1_core_controls_20261130/model.py')==p['model_source_sha256'];verify(prev['sources']);verify(prev['inputs'])
    folder=parent/'fixed';done=read(folder/'done.json');init=read(folder/'initialization.json');audit=read(parent/'training_audit.json')
    assert done['status']=='complete' and done['updates']==2560 and done['selected_epoch']==36 and done['all512_selected_outputs_replayed'];assert sha(folder/'model.pth')==p['checkpoint_sha256']==done['checkpoint_sha256'] and init['state_sha256']==p['initial_state_sha256'];assert audit['status']=='passed' and audit['parameters']==93814 and audit['all_optimizer_step_counters']==2560
    inputs=prev['inputs'].copy()
    for path in (parent/'prepared.json',parent/'preflight.json',parent/'training_audit.json',folder/'manifest.json'):
        inputs[path.resolve().relative_to(ROOT).as_posix()]=sha(path)
    for name,h in read(folder/'manifest.json')['files'].items():
        path=folder/name;assert sha(path)==h;inputs[path.resolve().relative_to(ROOT).as_posix()]=h
    for split in ('train','validation'):assert sha(ROOT/prev['data']/(split+'_queries.npz'))==protocol['data'][split+'_queries_sha256']
    sources=source_hashes(parent);out.mkdir(parents=True);dump(out/'prepared.json',dict(status='prepared',parent=parent.resolve().relative_to(ROOT).as_posix(),data=prev['data'],sources=sources,inputs=inputs,protocol_sha256=sha(HERE/'protocol.json'),parent_checkpoint_sha256=done['checkpoint_sha256'],history_batch_sha256=prev['history_batch_sha256'],parameters=PARAMS,widths=WIDTHS,variants=list(VARIANTS),new_variants=list(VARIANTS[1:])))
    print('CORE_WIDTH_PREPARED',flush=True)


def bindings(out):
    prep=read(out/'prepared.json');verify(prep['sources']);verify(prep['inputs']);assert prep['sources']==source_hashes(ROOT/prep['parent']);assert prep['protocol_sha256']==sha(HERE/'protocol.json');return prep


def construct(variant,device='cuda'):
    parent,_,_=previous.construct('fixed',device);assert state_hash(parent)==read(HERE/'protocol.json')['parent']['initial_state_sha256'];model=WidthCore(variant,original=parent).to(device);assert sum(p.numel() for p in model.parameters())==PARAMS[variant];retained={}
    for n,v in model.state_dict().items():
        torch.testing.assert_close(v,parent_slice(n,parent.state_dict()[n],variant),atol=0,rtol=0);retained[n]=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
    return model,parent,retained


def check(out):
    runtime=old.configure_cuda();prep=bindings(out);assert not(out/'preflight.json').exists();parent=ROOT/prep['parent'];old.same_runtime(runtime,read(parent/'preflight.json')['runtime']);folder=parent/'fixed';raw=dict(np.load(ROOT/prep['data']/'validation_queries.npz'));validation=batch_data(raw);args=[t[:8] for t in validation]
    baseline,reference,_=construct(VARIANTS[0]);baseline.eval();reference.eval()
    with torch.no_grad():
        original=reference(*args[:4]);new=baseline(*args[:4])
        for aa,bb in zip(original,new):
            for u,v in zip(aa,bb):torch.testing.assert_close(u,v,atol=0,rtol=0)
        assert float(objective(new,None,args[4],args[5]))==float(objective(original,None,args[4],args[5]))
    checks={}
    for variant in VARIANTS:
        model,_,retained=construct(variant);before=state_hash(model);model.train();outputs=model(*args[:4])
        for aa,bb in zip(original,outputs):torch.testing.assert_close(aa[0],bb[0],atol=0,rtol=0)
        loss=objective(outputs,None,args[4],args[5]);loss.backward();assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());assert state_hash(model)==before
        checks[variant]=dict(initial_state_sha256=before,retained=retained,parameters=PARAMS[variant],width=WIDTHS[variant],all_gradients_finite=True,all4_stage_positions_exact=True)
    ck=torch.load(folder/'model.pth',map_location='cpu',weights_only=False);baseline.load_state_dict(ck['model'],strict=True);pred,val=old.evaluate(baseline,validation)
    with np.load(folder/'validation_predictions.npz') as z:
        for n,v in pred.items():np.testing.assert_array_equal(v,z[n])
    assert val==ck['validation_loss'];comparison,rows,rawrows,decisions=replay(pred,raw);assert comparison==read(folder/'development_comparison.json')
    with np.load(folder/'decision.npz') as z:
        for n,v in decisions.items():np.testing.assert_array_equal(v,z[n])
    with np.load(folder/'counts.npz') as z:np.testing.assert_array_equal(rows,z['current']);np.testing.assert_array_equal(rawrows,z['unfiltered'])
    gen=torch.Generator(device='cuda').manual_seed(741702);hashes=[hashlib.sha256(torch.randperm(4096,device='cuda',generator=gen).cpu().numpy().tobytes()).hexdigest() for _ in range(40)];assert hashes==prep['history_batch_sha256'];bindings(out)
    dump(out/'preflight.json',dict(status='passed',prepared_sha256=sha(out/'prepared.json'),sources=prep['sources'],inputs=prep['inputs'],runtime=runtime,initial_baseline_outputs_exact=True,all_variants_physical_outputs_exact_on_sample=True,initial_sample_n=8,variants=checks,all512_baseline_outputs_exact=True,baseline_decisions_counts_exact=True,baseline_validation_loss=val,all40_batch_hashes_exact=True,optimizer_steps=0));print('CORE_WIDTH_PREFLIGHT_PASS',flush=True)


def train(out,variant):
    assert variant in VARIANTS[1:];runtime=old.configure_cuda();prep=bindings(out);pf=read(out/'preflight.json');assert pf['status']=='passed' and pf['prepared_sha256']==sha(out/'prepared.json') and pf['sources']==prep['sources'];old.same_runtime(runtime,pf['runtime']);folder=out/variant;folder.mkdir(exist_ok=False)
    raw={s:dict(np.load(ROOT/prep['data']/(s+'_queries.npz'))) for s in ('train','validation')};training,validation=[batch_data(raw[s]) for s in ('train','validation')];model,_,retained=construct(variant);assert state_hash(model)==pf['variants'][variant]['initial_state_sha256'] and retained==pf['variants'][variant]['retained'];settings=read(HERE/'protocol.json')['training'];save_torch(folder/'initial_state.pth',dict(model=state_copy(model),variant=variant))
    init=dict(variant=variant,parameters=PARAMS[variant],width=WIDTHS[variant],state_sha256=state_hash(model),initial_checkpoint_sha256=sha(folder/'initial_state.pth'),retained=retained,settings=settings,sources=prep['sources'],prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),runtime=runtime);dump(folder/'initialization.json',init)
    optimizer=torch.optim.AdamW([dict(params=list(model.parameters()),lr=.0003,weight_decay=.0001),dict(params=[],lr=.0001,weight_decay=0)]);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,40,eta_min=.00003);generator=torch.Generator(device='cuda').manual_seed(741702);history=[];best=float('inf');state=None;best_epoch=None;updates=0;started=time.monotonic()
    for epoch in range(40):
        model.train();total=0.;ids=torch.randperm(4096,device='cuda',generator=generator);batch_sha=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest();assert batch_sha==prep['history_batch_sha256'][epoch]
        for index in ids.split(64):
            x,p,b,v,t,k=[z[index] for z in training];optimizer.zero_grad(set_to_none=True);loss=objective(model(x,p,b,v),None,t,k);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(loss) and torch.isfinite(norm);optimizer.step();updates+=1;total+=float(loss.detach())*len(index)
        scheduler.step();_,val=old.evaluate(model,validation);row=dict(epoch=epoch+1,train_loss=total/4096,validation_loss=val,batch_sha256=batch_sha,updates=updates,seconds=time.monotonic()-started);history.append(row);dump(folder/('epoch_%02d.json'%(epoch+1)),row);print('CORE_WIDTH_EPOCH',variant,row,flush=True)
        if val<best:best=val;state=state_copy(model);best_epoch=epoch+1
    assert updates==2560 and int(model.training_guard_counts.sum())==4096*40*10*4
    save_torch(folder/'final_state.pth',dict(model=state_copy(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),batch_rng=generator.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=40,updates=2560,initialization=init));save_torch(folder/'model.pth',dict(model=state,variant=variant,epoch=best_epoch,validation_loss=best,initialization=init,sources=prep['sources']))
    model.load_state_dict(state);pred,val=old.evaluate(model,validation);again,v2=old.evaluate(model,validation);assert val==v2==best
    for n in pred:np.testing.assert_array_equal(pred[n],again[n])
    with np.load(ROOT/prep['parent']/'fixed/validation_predictions.npz') as z:np.testing.assert_array_equal(pred['parameters'],z['parameters'])
    save_npz(folder/'validation_predictions.npz',**pred);comparison,rows,rawrows,decisions=replay(pred,raw['validation']);dump(folder/'development_comparison.json',comparison);save_npz(folder/'counts.npz',current=rows,unfiltered=rawrows);save_npz(folder/'decision.npz',**decisions);dump(folder/'history.json',history);bindings(out)
    dump(folder/'done.json',dict(status='complete',variant=variant,selected_epoch=best_epoch,epoch=40,updates=2560,parameters=PARAMS[variant],width=WIDTHS[variant],validation_loss=best,checkpoint_sha256=sha(folder/'model.pth'),all512_selected_outputs_replayed=True,all512_parameters_parent_exact=True,guard_choices=model.training_guard_counts.cpu().tolist(),sources=prep['sources'],runtime=runtime,prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),seconds=time.monotonic()-started));dump(folder/'manifest.json',dict(files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}));print('CORE_WIDTH_TRAINING_COMPLETE',variant,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('prepare','check','train'),required=True);ap.add_argument('--parent',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--variant',choices=VARIANTS);a=ap.parse_args()
    if a.mode=='prepare':prepare(a.parent,a.out)
    elif a.mode=='check':check(a.out)
    else:train(a.out,a.variant)
