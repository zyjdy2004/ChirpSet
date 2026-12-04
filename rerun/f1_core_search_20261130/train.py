"""Fixed-budget structural deletion study; old compact training is read-only."""
from pathlib import Path
import argparse,hashlib,json,os,platform,sys,time,zipfile
import numpy as np
import scipy
import tqdm
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from rerun.f1_core_search_20261130.model import CoreChirpSet,VARIANTS,STAGE_MODULES
import common
from common import DampedCountNet
from compact_model import CompactChirpSet
from set_experiment import batch_data
from frft_set_experiment import state_hash
from localization_objective import objective
from damped_count_experiment import replay
PARAMS=dict(untied_frft=345605,untied_wave=340132,shared_frft=99578,shared_wave=94105)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def save_npz(p,**v):
    with Path(p).open('xb') as f:np.savez_compressed(f,**v)
def save_torch(p,v):
    with Path(p).open('xb') as f:torch.save(v,f)
def state_copy(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def source_hashes():
    paths={HERE/n for n in ('protocol.json','model.py','test_model.py','train.py','test_train.py')}
    for module in tuple(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file:
            p=Path(file).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/'.deps') and (not p.is_relative_to(HERE) or p.name in ('model.py','train.py')):paths.add(p)
    # Bind the historical constructor/training settings and loss closure too.
    for n in ('compact_model.py','compact_protocol.json','train_compact.py'):paths.add(ROOT/'rerun/ojsp_selected_20261126'/n)
    for n in common.selected_sources():paths.add(ROOT/'rerun/multicomponent_f1'/n)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}
def verify_hashes(hashes):
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel


def retained_source_name(name,shared):
    parts=name.split('.')
    if shared and parts[0] in STAGE_MODULES:
        assert parts[1]=='0';parts[1]='0'
    return '.'.join(parts)


def construct(variant,device='cuda'):
    p=read(HERE/'protocol.json');torch.manual_seed(p['training']['initialization']);original=DampedCountNet('coordinate').to(device)
    assert state_hash(original)==p['baseline']['original_initial_state_sha256']
    parent=CompactChirpSet('compact_fixed',original=original).to(device);assert state_hash(parent)==p['baseline']['compact_initial_state_sha256']
    model=CoreChirpSet(variant,original=parent).to(device);assert sum(v.numel() for v in model.parameters())==PARAMS[variant]
    source=parent.state_dict();retained={}
    for name,value in model.state_dict().items():
        reference=retained_source_name(name,model.share_stage);torch.testing.assert_close(value,source[reference],atol=0,rtol=0);retained[name]=dict(source=reference,sha256=hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest())
    return model,parent,retained


def configure_cuda():
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'];assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    # Do not introduce deterministic_algorithms=True: historical training did not.
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,tqdm=tqdm.__version__,torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),tf32_matmul=False,tf32_cudnn=False,threads=torch.get_num_threads())


def same_runtime(actual,expected):
    keys=('python','numpy','scipy','tqdm','torch','cuda','device','deterministic_algorithms','tf32_matmul','tf32_cudnn','threads')
    assert all(actual[k]==expected[k] for k in keys),('Runtime changed since preflight',actual,expected)


def prepare(data,baseline,out):
    assert not out.exists();p=read(HERE/'protocol.json');inputs={}
    for split,n in (('train',4096),('validation',512)):
        path=data/(split+'_queries.npz');assert sha(path)==p['data'][split+'_queries_sha256'];inputs[path.resolve().relative_to(ROOT).as_posix()]=sha(path)
        with np.load(path) as z:assert z['signals'].shape==(n,128) and z['initial'].shape==(n,32,2) and z['valid'].all()
    d=read(baseline/'done.json');init=read(baseline/'initialization.json');assert d['status']=='complete' and d['checkpoint_sha256']==p['baseline']['checkpoint_sha256']==sha(baseline/'model.pth');assert init['full_state_sha256']==p['baseline']['compact_initial_state_sha256'];assert d['epoch']==34
    for name in ('model.pth','done.json','initialization.json','history.json','validation_predictions.npz','development_comparison.json','counts.npz','decision.npz'):
        path=baseline/name;inputs[path.resolve().relative_to(ROOT).as_posix()]=sha(path)
    for rel,h in init['sources'].items():assert sha(ROOT/'rerun/ojsp_selected_20261126'/rel)==h,rel
    for rel,h in init['backbone_sources'].items():assert sha(ROOT/'rerun/multicomponent_f1'/rel)==h,rel
    hist=read(baseline/'history.json');assert len(hist)==40 and [x['epoch'] for x in hist]==list(range(1,41));assert min(range(40),key=lambda i:hist[i]['validation_loss'])+1==34
    out.mkdir(parents=True);dump(out/'prepared.json',dict(status='prepared',sources=source_hashes(),inputs=inputs,protocol_sha256=sha(HERE/'protocol.json'),data=data.resolve().relative_to(ROOT).as_posix(),baseline=baseline.resolve().relative_to(ROOT).as_posix(),baseline_checkpoint_sha256=sha(baseline/'model.pth'),history_batch_sha256=[h['batch_sha256'] for h in hist],variants=list(VARIANTS),new_variants=p['new_training_variants'],parameters=PARAMS))
    print('F1_CORE_PREPARED',flush=True)


def bindings(out):
    prep=read(out/'prepared.json');assert prep['sources']==source_hashes();verify_hashes(prep['sources']);verify_hashes(prep['inputs']);return prep


@torch.no_grad()
def evaluate(model,data):
    model.eval();arrays=[[],[],[]];total=0.
    for first in range(0,len(data[0]),16):
        x,p,b,v,t,k=[z[first:first+16] for z in data];output=model(x,p,b,v);total+=float(objective(output,None,t,k))*len(x)
        for dest,value in zip(arrays,(output[-1][0],output[-1][1],output[-1][2].softmax(-1))):dest.append(value.cpu().numpy())
    return dict(zip(('parameters','quality','cardinality'),[np.concatenate(v) for v in arrays])),total/len(data[0])


def check(out):
    runtime=configure_cuda();prep=bindings(out);assert not(out/'preflight.json').exists();baseline=ROOT/prep['baseline'];data=ROOT/prep['data'];raw=dict(np.load(data/'validation_queries.npz'));validation=batch_data(raw)
    model,parent,_=construct('untied_frft');checkpoint=torch.load(baseline/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['model'],strict=True);parent.load_state_dict(checkpoint['model'],strict=True)
    model.eval();parent.eval()
    with torch.no_grad():
        args=[v[:16] for v in validation[:4]];aa=model(*args);bb=parent(*args)
        for a,b in zip(aa,bb):
            for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=0,rtol=0)
    pred,val=evaluate(model,validation);expected=np.load(baseline/'validation_predictions.npz')
    for name,value in pred.items():np.testing.assert_array_equal(value,expected[name])
    assert val==checkpoint['validation_loss']==read(baseline/'done.json')['validation_loss'];expected.close()
    comparison,rows,rawrows,decision=replay(pred,raw);assert comparison==read(baseline/'development_comparison.json')
    with np.load(baseline/'decision.npz') as z:
        for name,value in decision.items():np.testing.assert_array_equal(value,z[name])
    with np.load(baseline/'counts.npz') as z:np.testing.assert_array_equal(rows,z['current']);np.testing.assert_array_equal(rawrows,z['unfiltered'])
    reports={};del model,parent;torch.cuda.empty_cache()
    for variant in prep['new_variants']:
        model,parent,retained=construct(variant);model.train();args=[v[:8] for v in validation];output=model(*args[:4]);loss=objective(output,None,args[4],args[5]);loss.backward();assert torch.isfinite(loss);assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());assert int(model.training_guard_counts.sum())==8*10*4
        reports[variant]=dict(parameters=sum(p.numel() for p in model.parameters()),initial_state_sha256=state_hash(model),retained=retained,loss=float(loss),finite_gradients=True,unique_stage_blocks=len(model.wave),frft_present=hasattr(model,'frft'))
        del model,parent;torch.cuda.empty_cache()
    gen=torch.Generator(device='cuda').manual_seed(741702);hashes=[hashlib.sha256(torch.randperm(4096,device='cuda',generator=gen).cpu().numpy().tobytes()).hexdigest() for _ in range(40)];assert hashes==prep['history_batch_sha256'];bindings(out)
    dump(out/'preflight.json',dict(status='passed',prepared_sha256=sha(out/'prepared.json'),sources=prep['sources'],inputs=prep['inputs'],baseline_512_outputs_exact=True,baseline_decisions_counts_exact=True,baseline_validation_loss=val,all_40_batch_hashes_exact=True,variants=reports,runtime=runtime,optimizer_steps=0))
    print('F1_CORE_PREFLIGHT_PASS',flush=True)


def train(out,variant):
    runtime=configure_cuda();prep=bindings(out);assert variant in prep['new_variants'];pf=read(out/'preflight.json');assert pf['status']=='passed' and pf['prepared_sha256']==sha(out/'prepared.json');assert pf['sources']==prep['sources'];same_runtime(runtime,pf['runtime']);p=read(HERE/'protocol.json');settings=p['training'];folder=out/variant;folder.mkdir(parents=True,exist_ok=False)
    raw={s:dict(np.load(ROOT/prep['data']/(s+'_queries.npz'))) for s in ('train','validation')};training,validation=[batch_data(raw[s]) for s in ('train','validation')]
    model,_,retained=construct(variant);initial=state_copy(model);assert state_hash(model)==pf['variants'][variant]['initial_state_sha256'];save_torch(folder/'initial_state.pth',dict(model=initial,variant=variant));init=dict(variant=variant,parameters=PARAMS[variant],state_sha256=state_hash(model),initial_checkpoint_sha256=sha(folder/'initial_state.pth'),retained=retained,settings=settings,sources=prep['sources'],prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),runtime=runtime);dump(folder/'initialization.json',init)
    optimizer=torch.optim.AdamW([dict(params=list(model.parameters()),lr=settings['learning_rate'],weight_decay=settings['weight_decay']),dict(params=[],lr=.0001,weight_decay=0)])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,40,eta_min=settings['minimum_learning_rate']);generator=torch.Generator(device='cuda').manual_seed(settings['batch_seed']);history=[];best=float('inf');best_state=None;best_epoch=None;started=time.monotonic();updates=0
    for epoch in range(40):
        model.train();total=0.;order=torch.randperm(4096,device='cuda',generator=generator);h=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest();assert h==prep['history_batch_sha256'][epoch]
        for ids in order.split(64):
            x,initial_p,b,v,t,k=[z[ids] for z in training];optimizer.zero_grad(set_to_none=True);loss=objective(model(x,initial_p,b,v),None,t,k);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(loss) and torch.isfinite(norm);optimizer.step();updates+=1;total+=float(loss.detach())*len(ids)
            if model.use_frft:
                with torch.no_grad():model.frft.orders.clamp_(.25,1.75)
        schedule.step();_,value=evaluate(model,validation);row=dict(epoch=epoch+1,train_loss=total/4096,validation_loss=value,batch_sha256=h,updates=updates,seconds=time.monotonic()-started);history.append(row);dump(folder/('epoch_{:02d}.json'.format(epoch+1)),row);print('F1_CORE_EPOCH',variant,json.dumps(row),flush=True)
        if value<best:best=value;best_epoch=epoch+1;best_state=state_copy(model)
    assert updates==2560 and int(model.training_guard_counts.sum())==4096*40*10*4
    save_torch(folder/'final_state.pth',dict(model=state_copy(model),optimizer=optimizer.state_dict(),scheduler=schedule.state_dict(),batch_rng=generator.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=40,updates=2560,initialization=init))
    save_torch(folder/'model.pth',dict(model=best_state,epoch=best_epoch,validation_loss=best,variant=variant,initialization=init,sources=prep['sources']));model.load_state_dict(best_state);pred,value=evaluate(model,validation);again,v2=evaluate(model,validation);assert value==v2==best
    for name in pred:np.testing.assert_array_equal(pred[name],again[name])
    save_npz(folder/'validation_predictions.npz',**pred);comparison,rows,rawrows,decisions=replay(pred,raw['validation']);dump(folder/'development_comparison.json',comparison);save_npz(folder/'decision.npz',**decisions);save_npz(folder/'counts.npz',current=rows,unfiltered=rawrows);dump(folder/'history.json',history);bindings(out)
    dump(folder/'done.json',dict(status='complete',variant=variant,selected_epoch=best_epoch,epoch=40,updates=2560,validation_loss=best,parameters=PARAMS[variant],seconds=time.monotonic()-started,all512_selected_outputs_replayed=True,guard_choices=model.training_guard_counts.cpu().tolist(),runtime=runtime,sources=prep['sources'],prepared_sha256=sha(out/'prepared.json'),preflight_sha256=sha(out/'preflight.json'),checkpoint_sha256=sha(folder/'model.pth')))
    dump(folder/'manifest.json',dict(files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}));print('F1_CORE_TRAINING_COMPLETE',variant,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('prepare','check','train'),required=True);ap.add_argument('--data',type=Path);ap.add_argument('--baseline',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--variant',choices=VARIANTS);a=ap.parse_args()
    if a.mode=='prepare':prepare(a.data,a.baseline,a.out)
    elif a.mode=='check':check(a.out)
    else:train(a.out,a.variant)
