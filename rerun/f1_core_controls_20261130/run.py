"""One matched fixed-control training run; frozen learned core is read-only."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from rerun.f1_core_search_20261130 import train as old
from rerun.f1_core_controls_20261130.model import SharedControlCore
from frft_set_experiment import state_hash
from set_experiment import batch_data
from localization_objective import objective
from damped_count_experiment import replay
PARAMS={'learned':94105,'fixed':93814}
sha,read,dump,save_npz,save_torch,state_copy=old.sha,old.read,old.dump,old.save_npz,old.save_torch,old.state_copy


def verify(hashes):
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel


def source_hashes(parent):
    sources=read(parent/'prepared.json')['sources'].copy();verify(sources)
    for rel in ('rerun/f1_core_search_20261130/evaluate.py',):sources[rel]=sha(ROOT/rel)
    for name in ('protocol.json','model.py','test_model.py','run.py','test_run.py'):
        p=HERE/name;sources[p.relative_to(ROOT).as_posix()]=sha(p)
    return sources


def prepare(parent,out):
    assert not out.exists();protocol=read(HERE/'protocol.json');previous=read(parent/'prepared.json');p=protocol['parent']
    assert sha(parent/'prepared.json')==p['prepared_sha256'] and sha(parent/'preflight.json')==p['preflight_sha256'];assert previous['protocol_sha256']==p['protocol_sha256'] and sha(ROOT/'rerun/f1_core_search_20261130/model.py')==p['model_source_sha256'];verify(previous['sources']);verify(previous['inputs'])
    folder=parent/'shared_wave';done=read(folder/'done.json');init=read(folder/'initialization.json');assert done['status']=='complete' and done['updates']==2560 and done['selected_epoch']==40 and done['all512_selected_outputs_replayed'];assert sha(folder/'model.pth')==p['selected_checkpoint_sha256']==done['checkpoint_sha256'] and init['state_sha256']==p['initial_state_sha256'];assert read(parent/'training_audit/shared_wave.json')['status']=='passed'
    inputs=previous['inputs'].copy()
    for path in (parent/'prepared.json',parent/'preflight.json',parent/'training_audit/shared_wave.json',folder/'manifest.json'):
        inputs[path.resolve().relative_to(ROOT).as_posix()]=sha(path)
    for name,h in read(folder/'manifest.json')['files'].items():
        path=folder/name;assert sha(path)==h;inputs[path.resolve().relative_to(ROOT).as_posix()]=h
    data=ROOT/previous['data']
    for split in ('train','validation'):assert sha(data/(split+'_queries.npz'))==protocol['data'][split+'_queries_sha256']
    out.mkdir(parents=True);dump(out/'prepared.json',dict(status='prepared',parent=parent.resolve().relative_to(ROOT).as_posix(),data=previous['data'],sources=source_hashes(parent),inputs=inputs,protocol_sha256=sha(HERE/'protocol.json'),parent_checkpoint_sha256=done['checkpoint_sha256'],history_batch_sha256=previous['history_batch_sha256'],parameters=PARAMS,models=['learned','fixed']))
    print('CORE_CONTROLS_PREPARED',flush=True)


def bindings(out):
    prep=read(out/'prepared.json');verify(prep['sources']);verify(prep['inputs']);assert prep['sources']==source_hashes(ROOT/prep['parent']);assert prep['protocol_sha256']==sha(HERE/'protocol.json');return prep


def construct(variant,device='cuda'):
    parent,_,_=old.construct('shared_wave',device);assert state_hash(parent)==read(HERE/'protocol.json')['parent']['initial_state_sha256'];model=SharedControlCore(variant,original=parent).to(device);assert sum(p.numel() for p in model.parameters())==PARAMS[variant]
    retained={}
    for n,v in model.state_dict().items():
        torch.testing.assert_close(v,parent.state_dict()[n],atol=0,rtol=0);retained[n]=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
    return model,parent,retained


def check(out):
    runtime=old.configure_cuda();prep=bindings(out);assert not(out/'preflight.json').exists();parent=ROOT/prep['parent'];old.same_runtime(runtime,read(parent/'preflight.json')['runtime']);folder=parent/'shared_wave';data=ROOT/prep['data'];raw=dict(np.load(data/'validation_queries.npz'));validation=batch_data(raw)
    learned,previous,_=construct('learned');fixed,_,retained=construct('fixed');args=[t[:8] for t in validation]
    learned.eval();fixed.eval()
    with torch.no_grad():
        for a,b in zip(learned(*args[:4]),fixed(*args[:4])):
            for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=0,rtol=0)
    initial_sha=state_hash(fixed);fixed.train();loss=objective(fixed(*args[:4]),None,args[4],args[5]);loss.backward();assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in fixed.parameters());assert initial_sha==state_hash(fixed)
    ck=torch.load(folder/'model.pth',map_location='cpu',weights_only=False);learned.load_state_dict(ck['model'],strict=True);previous.load_state_dict(ck['model'],strict=True)
    with torch.no_grad():
        learned.eval();previous.eval()
        for a,b in zip(learned(*args[:4]),previous(*args[:4])):
            for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=0,rtol=0)
    prediction,val=old.evaluate(learned,validation)
    with np.load(folder/'validation_predictions.npz') as z:
        for n,v in prediction.items():np.testing.assert_array_equal(v,z[n])
    assert val==ck['validation_loss'];comparison,rows,rawrows,decisions=replay(prediction,raw);assert comparison==read(folder/'development_comparison.json')
    with np.load(folder/'decision.npz') as z:
        for n,v in decisions.items():np.testing.assert_array_equal(v,z[n])
    with np.load(folder/'counts.npz') as z:np.testing.assert_array_equal(rows,z['current']);np.testing.assert_array_equal(rawrows,z['unfiltered'])
    gen=torch.Generator(device='cuda').manual_seed(741702);hashes=[hashlib.sha256(torch.randperm(4096,device='cuda',generator=gen).cpu().numpy().tobytes()).hexdigest() for _ in range(40)];assert hashes==prep['history_batch_sha256'];bindings(out)
    dump(out/'preflight.json',dict(status='passed',prepared_sha256=sha(out/'prepared.json'),sources=prep['sources'],inputs=prep['inputs'],runtime=runtime,initial_outputs_exact=True,initial_fixed_state_sha256=initial_sha,initial_retained=retained,fixed_parameters=93814,learned_parameters=94105,fixed_gradients_finite=True,all512_learned_outputs_exact=True,learned_decisions_counts_exact=True,learned_validation_loss=val,all40_batch_hashes_exact=True,optimizer_steps=0))
    print('CORE_CONTROLS_PREFLIGHT_PASS',flush=True)


def train(out):
    runtime=old.configure_cuda();prep=bindings(out);pf=read(out/'preflight.json');assert pf['status']=='passed' and pf['prepared_sha256']==sha(out/'prepared.json') and pf['sources']==prep['sources'];old.same_runtime(runtime,pf['runtime']);folder=out/'fixed';folder.mkdir(exist_ok=False)
    raw={s:dict(np.load(ROOT/prep['data']/(s+'_queries.npz'))) for s in ('train','validation')};training,validation=[batch_data(raw[s]) for s in ('train','validation')];model,_,retained=construct('fixed');assert state_hash(model)==pf['initial_fixed_state_sha256'];assert retained==pf['initial_retained'];settings=read(HERE/'protocol.json')['training'];save_torch(folder/'initial_state.pth',dict(model=state_copy(model),variant='fixed'))
    init=dict(variant='fixed',parameters=93814,state_sha256=state_hash(model),initial_checkpoint_sha256=sha(folder/'initial_state.pth'),retained=retained,settings=settings,sources=prep['sources'],prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),runtime=runtime);dump(folder/'initialization.json',init)
    optimizer=torch.optim.AdamW([dict(params=list(model.parameters()),lr=.0003,weight_decay=.0001),dict(params=[],lr=.0001,weight_decay=0)]);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,40,eta_min=.00003);generator=torch.Generator(device='cuda').manual_seed(741702);history=[];best=float('inf');state=None;best_epoch=None;updates=0;started=time.monotonic()
    for epoch in range(40):
        model.train();total=0.;ids=torch.randperm(4096,device='cuda',generator=generator);batch_sha=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest();assert batch_sha==prep['history_batch_sha256'][epoch]
        for index in ids.split(64):
            x,p,b,v,t,k=[z[index] for z in training];optimizer.zero_grad(set_to_none=True);loss=objective(model(x,p,b,v),None,t,k);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(loss) and torch.isfinite(norm);optimizer.step();updates+=1;total+=float(loss.detach())*len(index)
        scheduler.step();_,val=old.evaluate(model,validation);row=dict(epoch=epoch+1,train_loss=total/4096,validation_loss=val,batch_sha256=batch_sha,updates=updates,seconds=time.monotonic()-started);history.append(row);dump(folder/('epoch_%02d.json'%(epoch+1)),row);print('CORE_CONTROLS_EPOCH',json.dumps(row),flush=True)
        if val<best:best=val;state=state_copy(model);best_epoch=epoch+1
    assert updates==2560 and int(model.training_guard_counts.sum())==4096*40*10*4
    save_torch(folder/'final_state.pth',dict(model=state_copy(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),batch_rng=generator.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=40,updates=2560,initialization=init));save_torch(folder/'model.pth',dict(model=state,variant='fixed',epoch=best_epoch,validation_loss=best,initialization=init,sources=prep['sources']))
    model.load_state_dict(state);pred,val=old.evaluate(model,validation);again,v2=old.evaluate(model,validation);assert val==v2==best
    for n in pred:np.testing.assert_array_equal(pred[n],again[n])
    save_npz(folder/'validation_predictions.npz',**pred);comparison,rows,rawrows,decisions=replay(pred,raw['validation']);dump(folder/'development_comparison.json',comparison);save_npz(folder/'counts.npz',current=rows,unfiltered=rawrows);save_npz(folder/'decision.npz',**decisions);dump(folder/'history.json',history);bindings(out)
    dump(folder/'done.json',dict(status='complete',variant='fixed',selected_epoch=best_epoch,epoch=40,updates=2560,parameters=93814,validation_loss=best,checkpoint_sha256=sha(folder/'model.pth'),all512_selected_outputs_replayed=True,guard_choices=model.training_guard_counts.cpu().tolist(),sources=prep['sources'],runtime=runtime,prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),seconds=time.monotonic()-started));dump(folder/'manifest.json',dict(files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}));print('CORE_CONTROLS_TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('prepare','check','train'),required=True);ap.add_argument('--parent',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.mode=='prepare':prepare(a.parent,a.out)
    elif a.mode=='check':check(a.out)
    else:train(a.out)
