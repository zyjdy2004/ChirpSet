"""Bounded independent experiment of joint, signal-conditioned peak decisions.

The archived backbone and six-method benchmark are immutable. Train/calibration
and test draws have disjoint fixed seeds. Truth is used only for labels/scoring.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'rerun'), str(ROOT/'rerun/gidlund_20261124')]
from model import L_FRFT_Net
from gen_data_unified import SharedSignalGenerator
from evaluate import load_model, matching
from gpu_backend import GPUBackend, threshold
from ls_detection import DetectionLS, fit_path, predictions

SEEDS = dict(train=741203, validation=741204, test=741205)
M = 32
BASE_DIM = 33


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts(pred, truth):
    r = matching(np.asarray(pred).reshape(-1, 2), np.asarray(truth).reshape(-1, 2))
    return [r[k] for k in ('tp', 'fp', 'fn', 'sse_f', 'sse_g')]


def summarize(rows):
    s = np.asarray(rows).sum(0)
    return dict(tp=int(s[0]), fp=int(s[1]), fn=int(s[2]),
                precision=float(s[0]/max(s[0]+s[1], 1)),
                recall=float(s[0]/max(s[0]+s[2], 1)),
                f1=float(2*s[0]/max(2*s[0]+s[1]+s[2], 1)))


def make_signals(split):
    np.random.seed(SEEDS[split])
    gen = SharedSignalGenerator()
    rows = []
    if split == 'test':
        settings = [(s, k, f'snr{s:+d}_k{k}') for s in (-10, -5, 0, 5, 10, 20)
                    for k in (3, 6, 9) for _ in range(32)]
        settings += [(None, None, 'mixed') for _ in range(256)]
    else:
        settings = [(None, None, split) for _ in range(4096 if split == 'train' else 512)]
    signals = []; truths = []; ks = []; snrs = []; groups = []
    for snr, k, tag in settings:
        snr = float(np.random.uniform(-15, 30) if snr is None else snr)
        k = int(np.random.randint(2, 11) if k is None else k)
        if split != 'test' and np.random.rand() < .1:
            x = (np.random.randn(128)+1j*np.random.randn(128))/np.sqrt(2)
            gt = np.empty((0, 2)); k = 0
        else:
            p = gen.generate_sample_params(num_components=k, close_pair_ratio=.3)
            x = gen.generate_signal(p['f_params'], p['gamma_params'], p['A_params'], snr)
            gt = np.column_stack((p['f_params'], p['gamma_params']))
        signals.append(x); truths.append(gt); ks.append(k); snrs.append(snr); groups.append(tag)
    truth = np.zeros((len(signals), 10, 2))
    for i, gt in enumerate(truths): truth[i, :len(gt)] = gt
    return dict(signals=np.array(signals), truth=truth, k=np.array(ks), snr=np.array(snrs), groups=np.array(groups))


@torch.no_grad()
def coherent_features(signals, parameters, valid):
    """One fixed linear ridge solve, local complex matches, and atom geometry."""
    x = torch.as_tensor(signals, device='cuda', dtype=torch.complex64)
    x /= x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    p = torch.as_tensor(parameters, device='cuda', dtype=torch.float32)
    mask = torch.as_tensor(valid, device='cuda')
    t = (torch.arange(128, device='cuda')-64)/128
    phase = 2*torch.pi*(p[..., 0, None]*t+.5*p[..., 1, None]*t.square())
    atoms = torch.exp(1j*phase)/np.sqrt(128)
    atoms *= mask[..., None]
    gram = atoms.conj() @ atoms.transpose(-1, -2)
    c = (atoms.conj()*x[:, None]).sum(-1)
    inv = torch.linalg.inv(gram+.05*torch.eye(M, device='cuda'))
    amplitude = (inv@c[..., None])[..., 0]
    residual = x-(atoms*amplitude[..., None]).sum(1)
    rss = residual.abs().square().sum(-1, keepdim=True)
    phase_ref = c.conj()/c.abs().clamp_min(1e-8)
    local = []
    for df in (-1., 0., 1.):
        for dg in (-4., 0., 4.):
            delta = torch.exp(-2j*torch.pi*(df*t+.5*dg*t.square()))
            z = (atoms.conj()*delta*x[:, None]).sum(-1)*phase_ref
            local.extend([z.real, z.imag, z.abs()])
    dechirped = atoms.conj()*x[:, None]
    for seg in dechirped.chunk(4, -1):
        z = seg.sum(-1)*phase_ref
        local.extend([z.real, z.imag, z.abs()])
    local.extend([amplitude.abs(), inv.diagonal(dim1=-2, dim2=-1).real,
                  amplitude.abs().square()/inv.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8),
                  rss.expand(-1, M), c.abs()])
    feat = torch.stack(local, -1)*mask[..., None]
    assert torch.isfinite(feat).all()
    return feat.cpu().numpy(), gram.abs().cpu().numpy()


def prepare(out, split):
    dest = out/(split+'.npz')
    if dest.exists():
        print('CACHE_EXISTS', dest, flush=True); return
    data = make_signals(split)
    model = load_model(L_FRFT_Net, ROOT/'trained_models/best_learn_frft.pth')
    backend = GPUBackend()
    params = []; features = []; masks = []; labels = []; accepted = []; full_counts = []
    started = time.monotonic()
    for start in range(0, len(data['signals']), 8):
        sig = data['signals'][start:start+8]
        inp = np.stack([sig.real, sig.imag], 1).astype(np.float32)
        inp /= inp.std(axis=(1, 2), keepdims=True)+1e-6
        with torch.no_grad(): native = model(torch.from_numpy(inp).cuda())[:, 0]
        for j, raw in enumerate(native):
            heat = backend.remap(raw, 'L-FRFT')
            h = (heat-heat.min())/(heat.max()-heat.min()+1e-10)
            mx = F.max_pool2d(F.pad(h[None, None], (5,4,5,4), mode='replicate'), 10, stride=1)[0,0]
            eligible = (h == mx) & (h > .001)
            eligible[:20] = False; eligible[-20:] = False
            eligible[:, :20] = False; eligible[:, -20:] = False
            rc = torch.nonzero(eligible); values = h[eligible]
            cut = threshold(h)
            yes = values > cut[eligible]
            physical = (rc[:, [1,0]].double()/1023-.5)*torch.tensor([64.,256.], device='cuda')
            i = start+j; gt = data['truth'][i, :data['k'][i]]
            full_counts.append(counts(physical[yes].cpu().numpy(), gt))
            ix = values.argsort(descending=True)[:M]; n = len(ix)
            p = np.zeros((M, 2), np.float32); f = np.zeros((M, BASE_DIM), np.float32)
            v = np.zeros(M, bool); a = np.zeros(M, bool); y = np.zeros(M, np.float32)
            if n:
                coords = rc[ix]; z = values[ix]; r,c = coords.T
                patch = torch.stack([h[(r+dr).clamp(0,1023), (c+dc).clamp(0,1023)]
                                     for dr in (-8,-4,0,4,8) for dc in (-8,-4,0,4,8)], -1)
                pos = physical[ix]
                f[:n] = torch.cat((pos/torch.tensor([32.,64.],device='cuda'),
                                  z[:,None], z.clamp_min(1e-6).log()[:,None],
                                  (z-cut[r,c])[:,None], yes[ix,None].double(),
                                  (torch.arange(n,device='cuda')/M)[:,None],
                                  heat.max().expand(n,1), patch), -1).float().cpu().numpy()
                p[:n] = pos.cpu().numpy(); v[:n] = True; a[:n] = yes[ix].cpu().numpy()
                if len(gt):
                    dist = np.linalg.norm((p[:n,None]-gt[None])/[64,256],axis=-1)
                    ri,ci = linear_sum_assignment(dist)
                    y[ri[dist[ri,ci]<.05]] = 1
            params.append(p); features.append(f); masks.append(v); labels.append(y); accepted.append(a)
        if (start+8)%256 == 0:
            print(json.dumps(dict(split=split, done=start+8, total=len(data['signals']),seconds=time.monotonic()-started)),flush=True)
    data.update(parameters=np.array(params), base_features=np.array(features), valid=np.array(masks),
                labels=np.array(labels), accepted=np.array(accepted), original_counts=np.array(full_counts))
    wave=[]; grams=[]
    for start in range(0,len(params),128):
        w,g=coherent_features(data['signals'][start:start+128],data['parameters'][start:start+128],data['valid'][start:start+128])
        wave.append(w);grams.append(g)
    data['wave_features']=np.concatenate(wave);data['gram']=np.concatenate(grams)
    np.savez_compressed(dest, **data)
    dump(dest.with_suffix('.json'),dict(status='complete',n=len(params),split=split,sha256=digest(dest),
        source=digest(__file__),model_sha256=digest(ROOT/'trained_models/best_learn_frft.pth'),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),seconds=time.monotonic()-started,
        baseline=summarize(full_counts),candidate_recall=float(data['labels'].sum()/max(data['k'].sum(),1))))
    print('PREPARED',split,flush=True)


class Interaction(nn.Module):
    def __init__(self,width=96):
        super().__init__();self.width=width
        self.norm=nn.LayerNorm(width);self.qkv=nn.Linear(width,width*3)
        self.pair=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,4))
        self.out=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))

    def forward(self,x,pair,valid):
        b,m,_=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,m,3,4,self.width//4).permute(2,0,3,1,4)
        score=q@k.transpose(-1,-2)/np.sqrt(self.width//4)
        score=score+self.pair(pair).permute(0,3,1,2)
        safe=valid.clone();safe[~valid.any(1),0]=True
        score=score.masked_fill(~safe[:,None,None,:],-1e4)
        x=x+self.out((score.softmax(-1)@v).transpose(1,2).reshape(b,m,self.width))
        return (x+self.ff(x))*valid[...,None]


class JointCandidateHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(dim,96),nn.GELU(),nn.LayerNorm(96))
        self.blocks=nn.ModuleList([Interaction() for _ in range(3)])
        self.logit=nn.Linear(96,1);nn.init.constant_(self.logit.bias,-1.)
        self.count=nn.Linear(96,11)

    def forward(self,feat,pair,valid):
        x=self.embed(feat)*valid[...,None]
        for block in self.blocks:x=block(x,pair,valid)
        pooled=x.sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        return self.logit(x)[...,0],self.count(pooled)


def tensors(data,mean,std,coherent):
    feat=np.concatenate((data['base_features'],data['wave_features']),-1)
    feat=(feat-mean)/std
    if not coherent:feat[...,BASE_DIM:]=0
    feat*=data['valid'][...,None]
    p=data['parameters'];delta=(p[:,:,None]-p[:,None,:])/[8,32]
    gram=data['gram'] if coherent else np.zeros_like(data['gram'])
    pair=np.concatenate([delta,gram[...,None]],-1).astype(np.float32)
    return [torch.as_tensor(x,device='cuda') for x in (feat.astype(np.float32),pair,data['valid'],data['labels'],data['k'])]


def loss_fn(logits,count_logits,valid,labels,k):
    bce=(F.binary_cross_entropy_with_logits(logits,labels,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
    prob=logits.sigmoid()*valid
    soft_f1=1-(2*(prob*labels).sum()+1)/(prob.sum()+labels.sum()+1)
    return bce+.5*soft_f1+.05*F.cross_entropy(count_logits,k)


@torch.no_grad()
def predict(model,ts):
    model.eval();logits=[];loss=[]
    for i in range(0,len(ts[0]),128):
        feat,pair,valid,labels,k=[v[i:i+128] for v in ts]
        z,c=model(feat,pair,valid);logits.append(z.sigmoid().cpu().numpy())
        loss.append(float(loss_fn(z,c,valid,labels,k))*len(z))
    return np.concatenate(logits),sum(loss)/len(ts[0])


def score(data,prob,tau):
    return np.array([counts(p[v&(z>tau)],g[:k]) for p,v,z,g,k in
                    zip(data['parameters'],data['valid'],prob,data['truth'],data['k'])])


def train_heads(out):
    train=dict(np.load(out/'train.npz'));val=dict(np.load(out/'validation.npz'))
    feats=np.concatenate([train['base_features'],train['wave_features']],-1)
    mean=feats[train['valid']].mean(0);std=feats[train['valid']].std(0).clip(.01)
    torch.manual_seed(741206);initial=JointCandidateHead(feats.shape[-1]).state_dict()
    for coherent,name in [(False,'heatmap_joint'),(True,'coherent_joint')]:
        torch.manual_seed(741207)
        model=JointCandidateHead(feats.shape[-1]).cuda();model.load_state_dict(initial)
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40,eta_min=3e-5)
        ts=tensors(train,mean,std,coherent);vs=tensors(val,mean,std,coherent)
        best=float('inf');history=[];started=time.monotonic()
        generator=torch.Generator(device='cuda').manual_seed(741208)
        for epoch in range(40):
            model.train();order=torch.randperm(len(ts[0]),generator=generator,device='cuda');total=0
            for ix in order.split(128):
                feat,pair,valid,labels,k=[v[ix] for v in ts]
                logits,c=model(feat,pair,valid);loss=loss_fn(logits,c,valid,labels,k)
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                total+=float(loss)*len(ix)
            scheduler.step();prob,vl=predict(model,vs)
            row=dict(epoch=epoch+1,train_loss=total/len(ts[0]),validation_loss=vl,seconds=time.monotonic()-started)
            history.append(row)
            if vl<best:
                best=vl
                torch.save(dict(model=model.state_dict(),mean=mean,std=std,coherent=coherent,epoch=epoch+1,
                                validation_loss=vl,source_sha256=digest(__file__),
                                train_sha256=digest(out/'train.npz'),validation_sha256=digest(out/'validation.npz')),
                           out/(name+'.pth'))
            dump(out/(name+'_history.json'),history)
            if (epoch+1)%5==0:print(name,json.dumps(row),flush=True)
        record=torch.load(out/(name+'.pth'),weights_only=False);model.load_state_dict(record['model'])
        prob,_=predict(model,vs)
        scored=[(summarize(score(val,prob,float(t))),float(t)) for t in np.linspace(.05,.95,19)]
        value,tau=max(scored,key=lambda r:r[0]['f1'])
        dump(out/(name+'_selection.json'),dict(threshold=tau,validation=value,epoch=record['epoch'],
            parameters=sum(p.numel() for p in model.parameters()),train_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
            checkpoint_sha256=digest(out/(name+'.pth')),candidates=[dict(threshold=t,**s) for s,t in scored]))
    base=[(summarize(score(val,val['base_features'][...,2],float(t))),float(t)) for t in np.linspace(.05,.95,19)]
    value,tau=max(base,key=lambda r:r[0]['f1'])
    dump(out/'threshold_selection.json',dict(threshold=tau,validation=value))
    print('TRAINING_COMPLETE',flush=True)


def evaluate_ls(out):
    data=dict(np.load(out/'test.npz'));solver=DetectionLS();paths=[];rss=[];started=time.monotonic()
    for i in range(0,len(data['signals']),32):
        p,r=fit_path(solver,torch.as_tensor(data['signals'][i:i+32],device='cuda'))
        paths.append(p);rss.append(r)
        print(json.dumps(dict(stage='ls',done=min(i+32,len(data['signals'])),seconds=time.monotonic()-started)),flush=True)
    paths=np.concatenate(paths);rss=np.concatenate(rss)
    pred=predictions(paths,rss);sc=np.array([counts(p,gt[:k]) for p,gt,k in zip(pred,data['truth'],data['k'])])
    np.savez_compressed(out/'test_ls.npz',paths=paths,rss=rss,counts=sc)
    dump(out/'test_ls.json',dict(status='complete',summary=summarize(sc),test_sha256=digest(out/'test.npz'),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),source_sha256=digest(__file__),seconds=time.monotonic()-started))


def evaluate_heads(out):
    test=dict(np.load(out/'test.npz'));result={};saved={}
    saved['original']=test['original_counts']
    tau=json.loads((out/'threshold_selection.json').read_text())['threshold']
    saved['threshold_only']=score(test,test['base_features'][...,2],tau)
    for name in ('heatmap_joint','coherent_joint'):
        rec=torch.load(out/(name+'.pth'),weights_only=False)
        assert rec['source_sha256']==digest(__file__)
        model=JointCandidateHead(len(rec['mean'])).cuda();model.load_state_dict(rec['model'])
        ts=tensors(test,rec['mean'],rec['std'],rec['coherent']);prob,_=predict(model,ts)
        tau=json.loads((out/(name+'_selection.json')).read_text())['threshold']
        saved[name]=score(test,prob,tau);saved[name+'|probability']=prob
    saved['LS']=np.load(out/'test_ls.npz')['counts']
    rng=np.random.default_rng(741209)
    for group in ['all',*dict.fromkeys(test['groups'])]:
        ix=np.arange(len(test['k'])) if group=='all' else np.flatnonzero(test['groups']==group)
        result[group]={name:summarize(value[ix]) for name,value in saved.items() if '|' not in name}
        if group in ('all','mixed'):
            diff=[]
            for _ in range(2000):
                sample=rng.choice(ix,len(ix),replace=True)
                diff.append(summarize(saved['coherent_joint'][sample])['f1']-summarize(saved['LS'][sample])['f1'])
            result[group]['coherent_minus_ls_paired_ci95']=np.quantile(diff,[.025,.975]).tolist()
    np.savez_compressed(out/'test_predictions.npz',**saved)
    dump(out/'summary.json',dict(status='complete',source_sha256=digest(__file__),groups=result,
        scope='Independent pilot. Frozen archived backbone; heads trained from random initialization. One initialization.',
        inputs={p.name:digest(p) for p in out.glob('*.npz')},gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['prepare','train','ls','evaluate'],required=True)
    p.add_argument('--split',choices=list(SEEDS));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available(),'All inference, fitting and training use a company GPU'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.mode=='prepare':prepare(a.out,a.split)
    elif a.mode=='train':train_heads(a.out)
    elif a.mode=='ls':evaluate_ls(a.out)
    else:evaluate_heads(a.out)


if __name__=='__main__':main()
