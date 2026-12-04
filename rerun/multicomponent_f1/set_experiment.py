"""Frozen-protocol continuous set decoder experiment, company GPUs only."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
import torch
import torch.nn.functional as F
import pilot
from pilot import dump,digest,counts,summarize,SEEDS
from set_model import ContinuousSetDecoder,set_loss,signal_features,cardinality_distribution
from set_decision import select
from chirp_ls import ChirpLS
from ls_detection import DetectionLS,fit_path,predictions


def prepare(out,parent,split):
    out.mkdir(parents=True,exist_ok=True)
    if split=='test' and not (out/'test.npz').exists():
        pilot.SEEDS['test']=741305
        data=pilot.make_signals('test');rng=np.random.default_rng(741310)
        data['signals']=np.concatenate([data['signals'],(rng.normal(size=(256,128))+1j*rng.normal(size=(256,128)))/np.sqrt(2)])
        data['truth']=np.concatenate([data['truth'],np.zeros((256,10,2))])
        data['k']=np.r_[data['k'],np.zeros(256,dtype=int)]
        data['snr']=np.r_[data['snr'],np.full(256,np.nan)]
        data['groups']=np.r_[data['groups'],np.full(256,'noise')]
        pilot.make_signals=lambda requested:data
        pilot.prepare(out,'test')
    source=(out if split=='test' else parent)/(split+'.npz')
    data=dict(np.load(source));dest=out/(split+'_queries.npz')
    if dest.exists():raise RuntimeError('Preserve existing query data')
    initial=[];features=[];valid=[];solver=ChirpLS();start=time.monotonic()
    for i in range(0,len(data['k']),64):
        x=torch.tensor(data['signals'][i:i+64],device='cuda',dtype=torch.complex64)
        x=x/x.abs().square().sum(1,keepdim=True).sqrt().clamp_min(1e-8)
        p=torch.tensor(data['parameters'][i:i+64,:16],device='cuda')
        p=p.maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
        v=torch.tensor(data['valid'][i:i+64,:16],device='cuda')
        t=(torch.arange(128,device='cuda')-64)/128
        def residual(p,mask):
            atoms=torch.exp(2j*torch.pi*(p[:,:,0,None]*t+.5*p[:,:,1,None]*t.square()))/np.sqrt(128)
            atoms=atoms*mask[...,None];gram=atoms.conj()@atoms.transpose(-1,-2)
            rhs=(atoms.conj()*x[:,None]).sum(-1)
            amp=torch.linalg.solve(gram+.05*torch.eye(p.shape[1],device='cuda'),rhs[...,None])[...,0]
            return x-(atoms*amp[...,None]).sum(1)
        for _ in range(16):
            r=residual(p,v);candidate,_=solver.coarse(r)
            p=torch.cat([p,candidate.float()[:,None]],1)
            v=torch.cat([v,torch.ones(len(p),1,dtype=torch.bool,device='cuda')],1)
        base=np.zeros((len(p),32,34),np.float32)
        base[:,:16,:33]=data['base_features'][i:i+64,:16]
        base[:,16:,-1]=1
        base[:,:,0:2]=p.cpu().numpy()/[32,64]
        initial.append(p.cpu().numpy());features.append(base);valid.append(v.cpu().numpy())
        if (i+64)%512==0:print('QUERIES',split,min(i+64,len(data['k'])),time.monotonic()-start,flush=True)
    result={key:data[key] for key in ('signals','truth','k','snr','groups','original_counts')}
    result.update(initial=np.concatenate(initial),base=np.concatenate(features),valid=np.concatenate(valid))
    np.savez_compressed(dest,**result)
    dump(dest.with_suffix('.json'),dict(status='complete',sha256=digest(dest),input_sha256=digest(source),
        source_sha256=digest(__file__),model_source_sha256=digest(Path(__file__).with_name('set_model.py')),
        n=len(data['k']),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),seconds=time.monotonic()-start))


def batch_data(data):
    return [torch.as_tensor(data[key],device='cuda',dtype=dtype) for key,dtype in
            [('signals',torch.complex64),('initial',torch.float32),('base',torch.float32),('valid',torch.bool),('truth',torch.float32),('k',torch.long)]]


@torch.no_grad()
def predict(model,data):
    model.eval();ps=[];rs=[];loss=0
    for i in range(0,len(data[0]),64):
        x,p,base,v,truth,k=[z[i:i+64] for z in data]
        outputs=model(x,p,base,v);value=set_loss(outputs,v,truth,k)
        ps.append(outputs[-1][0].cpu().numpy());rs.append(outputs[-1][1].sigmoid().cpu().numpy());loss+=float(value)*len(x)
    return np.concatenate(ps),np.concatenate(rs),loss/len(data[0])


def train(out,move):
    name='continuous' if move else 'fixed'
    train=dict(np.load(out/'train_queries.npz'));val=dict(np.load(out/'validation_queries.npz'))
    train_t=batch_data(train);val_t=batch_data(val)
    torch.manual_seed(741306);model=ContinuousSetDecoder(move=move).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40,eta_min=3e-5)
    rng=torch.Generator(device='cuda').manual_seed(741307);history=[];best=float('inf');started=time.monotonic()
    for epoch in range(40):
        model.train();order=torch.randperm(len(train['k']),device='cuda',generator=rng);total=0
        for ix in order.split(64):
            x,p,base,v,truth,k=[z[ix] for z in train_t]
            outputs=model(x,p,base,v);loss=set_loss(outputs,v,truth,k)
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            assert torch.isfinite(gn);optimizer.step();total+=float(loss)*len(ix)
        scheduler.step();_,_,vl=predict(model,val_t)
        row=dict(epoch=epoch+1,train_loss=total/len(train['k']),validation_loss=vl,seconds=time.monotonic()-started)
        history.append(row);dump(out/(name+'_history.json'),history);print(name,json.dumps(row),flush=True)
        if vl<best:
            best=vl
            torch.save(dict(model=model.state_dict(),move=move,epoch=epoch+1,validation_loss=vl,
                 source_sha256=digest(Path(__file__).with_name('set_model.py')),train_sha256=digest(out/'train_queries.npz'),
                 validation_sha256=digest(out/'validation_queries.npz')),out/(name+'.pth'))
    dump(out/(name+'_done.json'),dict(status='complete',best_validation_loss=best,seconds=time.monotonic()-started,
        parameters=sum(z.numel() for z in model.parameters()),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def fit_ls(out,parent,split):
    source=out/'test.npz' if split=='test' else parent/'validation.npz'
    data=dict(np.load(source));solver=DetectionLS();paths=[];rss=[];started=time.monotonic()
    for i in range(0,len(data['k']),32):
        p,r=fit_path(solver,torch.tensor(data['signals'][i:i+32],device='cuda'))
        paths.append(p);rss.append(r)
        print('LS',split,min(i+32,len(data['k'])),time.monotonic()-started,flush=True)
    np.savez_compressed(out/(split+'_ls.npz'),paths=np.concatenate(paths),rss=np.concatenate(rss))
    dump(out/(split+'_ls.json'),dict(status='complete',input_sha256=digest(source),
         seconds=time.monotonic()-started,gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def calibration(out,parent):
    data=np.load(parent/'validation.npz');fit=np.load(out/'validation_ls.npz');report={}
    for maximum in (20,10):
        rows=[]
        for penalty in (.3,.5,.7,1.,1.3,1.6,2.,3.):
            pred=predictions(fit['paths'][:,:maximum,:maximum],fit['rss'][:,:maximum+1],penalty)
            stats=[counts(p,gt[:k]) for p,gt,k in zip(pred,data['truth'],data['k'])]
            rows.append(dict(penalty=penalty,**summarize(stats)))
        report[str(maximum)]=dict(selection=max(rows,key=lambda z:z['f1']),candidates=rows)
    dump(out/'ls_selection.json',report)


def evaluation(out):
    data=dict(np.load(out/'test_queries.npz'));ts=batch_data(data);all_counts={'original':data['original_counts']};saved={}
    for move,name in ((False,'fixed'),(True,'continuous')):
        rec=torch.load(out/(name+'.pth'),weights_only=False)
        assert rec['source_sha256']==digest(Path(__file__).with_name('set_model.py'))
        model=ContinuousSetDecoder(move=move).cuda();model.load_state_dict(rec['model'])
        p,r,_=predict(model,ts);stats=[];selected_mask=np.zeros_like(data['valid'])
        for i,(params,prob,valid,gt,k) in enumerate(zip(p,r,data['valid'],data['truth'],data['k'])):
            ids=np.flatnonzero(valid);selected,_=select(prob[ids]);selected=ids[selected]
            selected_mask[i,selected]=True;stats.append(counts(params[selected],gt[:k]))
        all_counts[name]=np.array(stats);saved[name+'|parameters']=p;saved[name+'|probabilities']=r;saved[name+'|selected']=selected_mask
    fit=np.load(out/'test_ls.npz');selection=json.loads((out/'ls_selection.json').read_text())
    for name,maximum,penalty in [('LS_BIC',20,1.),('LS_validated',20,selection['20']['selection']['penalty']),
                                ('LS_count_prior',10,selection['10']['selection']['penalty'])]:
        pred=predictions(fit['paths'][:,:maximum,:maximum],fit['rss'][:,:maximum+1],penalty)
        all_counts[name]=np.array([counts(p,gt[:k]) for p,gt,k in zip(pred,data['truth'],data['k'])])
    report={};rng=np.random.default_rng(741309)
    for group in ['signal_present','mixed','noise',*dict.fromkeys(data['groups'])]:
        ix=np.flatnonzero(data['k']>0) if group=='signal_present' else np.flatnonzero(data['groups']==group)
        report[group]={name:summarize(value[ix]) for name,value in all_counts.items()}
        if group=='noise':
            for name,value in all_counts.items():
                report[group][name]['p_nonempty']=float((value[ix,1]>0).mean())
                report[group][name]['fp_per_signal']=float(value[ix,1].mean())
        if group in ('signal_present','mixed'):
            delta=[]
            for _ in range(2000):
                sample=rng.choice(ix,len(ix),replace=True)
                delta.append(summarize(all_counts['continuous'][sample])['f1']-summarize(all_counts['LS_validated'][sample])['f1'])
            report[group]['paired_continuous_minus_ls_validated_ci95']=np.quantile(delta,[.025,.975]).tolist()
    np.savez_compressed(out/'test_predictions.npz',**all_counts,**saved)
    dump(out/'summary.json',dict(status='complete',groups=report,ls_selection=selection,
        sources={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('set_model.py')]},
        test_sha256=digest(out/'test_queries.npz'),scope='Frozen-backbone continuous set decoder pilot, one initialization'))
    print(json.dumps({g:report[g] for g in ('signal_present','mixed','noise')},indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--mode',choices=['prepare','train','ls','calibrate','evaluate'],required=True)
    ap.add_argument('--split',choices=['train','validation','test']);ap.add_argument('--move',type=int,default=1);a=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available();a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='prepare':prepare(a.out,a.parent,a.split)
    elif a.mode=='train':train(a.out,bool(a.move))
    elif a.mode=='ls':fit_ls(a.out,a.parent,a.split)
    elif a.mode=='calibrate':calibration(a.out,a.parent)
    else:evaluation(a.out)


if __name__=='__main__':main()
