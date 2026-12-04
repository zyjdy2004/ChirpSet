"""Per-record single-target and close-pair evaluation of the archived models.

GPU transforms/inference/least squares; small assignment problems run on CPU.
All raw candidates are retained, including false detections and failed trials.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import zoom

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(Path(__file__).resolve().parent)]
from gpu_backend import GPUBackend,detect
from model import L_FRFT_Net
from model_2048 import L_FRFT_Net_2048
from baseline_methods import FRFTNetwork
from gen_data_unified import SharedSignalGenerator
from chirp_ls import ChirpLS

def save(path,obj):
    p=Path(path);q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2),encoding='utf-8');q.replace(p)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_model(cls,path):
    m=cls();state=torch.load(path,map_location='cpu',weights_only=False)
    if 'model' in state:state=state['model']
    elif 'model_state_dict' in state:state=state['model_state_dict']
    m.load_state_dict(state);return m.cuda().eval()

def native_peaks(h):
    mx=F.max_pool2d(h[None,None],5,stride=1,padding=2)[0,0]
    rc=torch.nonzero((h==mx)&(h>.1*h.max()));r,c=rc[:,0],rc[:,1]
    out=rc.double();ok=(r>0)&(r<h.shape[0]-1)&(c>0)&(c<h.shape[1]-1)
    rr,cc=r[ok],c[ok];z=h[rr,cc].double()
    dr=(h[rr+1,cc].double()-h[rr-1,cc].double())/(2*(2*z-h[rr+1,cc]-h[rr-1,cc])+1e-9)
    dc=(h[rr,cc+1].double()-h[rr,cc-1].double())/(2*(2*z-h[rr,cc+1]-h[rr,cc-1])+1e-9)
    out[ok,0]+=dr.clamp(-1,1);out[ok,1]+=dc.clamp(-1,1)
    return out.cpu().numpy()

def physical(rc,kind,shape):
    r,c=rc.T;H,W=shape
    if kind in ('L-FRFT','FRFT-Net'):
        return np.column_stack(((c/(W-1)-.5)*128,128*np.tan((r/(H-1)-.5)*np.pi/2)))
    if kind=='RFT':return np.column_stack(((c/W-.5)*128,(r/(H-1)-.5)*128))
    if kind=='LVD':return np.column_stack(((r/H-.5)*64,(c/W-.5)*128))
    if kind=='FRFT':
        p=.5+r/(H-1)
        return np.column_stack(((c/W-.5)*128/np.sin(p*np.pi/2),128*np.tan((p-1)*np.pi/2)))
    raise KeyError(kind)

def matching(pred,truth,radius=.05):
    if not len(pred):return dict(tp=0,fp=0,fn=len(truth),sse_f=0.,sse_g=0.)
    distance=np.linalg.norm((pred[:,None,:]-truth[None,:,:])/np.array([64.,256.]),axis=-1)
    # Match first, then apply the same cutoff used in the manuscript detector.
    i,j=linear_sum_assignment(distance);ok=distance[i,j]<radius
    sq=(pred[i[ok]]-truth[j[ok]])**2
    return dict(tp=int(ok.sum()),fp=int(len(pred)-ok.sum()),fn=int(len(truth)-ok.sum()),
                sse_f=float(sq[:,0].sum()),sse_g=float(sq[:,1].sum()))

def strict_pair(pred,truth,axis,gap):
    tol=np.array([min(.5,gap/3) if axis=='f' else .5,
                  min(2.,gap/3) if axis=='g' else 2.])
    if len(pred)!=2:return False
    cost=np.max(abs(pred[:,None,:]-truth[None,:,:])/tol,axis=-1)
    i,j=linear_sum_assignment(cost);return bool((cost[i,j]<1).all())

def make_single(n,snr,index):
    np.random.seed(2026112400+index);g=SharedSignalGenerator();x=[];gt=[];crb=[]
    t=g.t;D=np.column_stack((2*np.pi*t,np.pi*t*t,np.ones(128)))
    for _ in range(n):
        p=g.generate_sample_params(num_components=1)
        x.append(g.generate_signal(p['f_params'],p['gamma_params'],p['A_params'],snr))
        gt.append(np.column_stack((p['f_params'],p['gamma_params'])))
        # Single component, unknown complex amplitude and phase, circular AWGN.
        fim=2*10**(snr/10)*(D.T@D)
        crb.append(np.diag(np.linalg.inv(fim))[:2])
    return np.array(x),np.array(gt),np.array(crb)

def make_pair(n,snr,axis,gap,index):
    rng=np.random.default_rng(2026112500+index);t=(np.arange(128)-64)/128
    mid=np.column_stack((rng.uniform(-20,20,n),rng.uniform(-35,35,n)))
    delta=np.array([gap,0]) if axis=='f' else np.array([0,gap])
    gt=np.stack((mid-delta/2,mid+delta/2),1)
    phases=rng.uniform(-np.pi,np.pi,(n,2));amps=rng.uniform(.7,1.,(n,2))
    atoms=np.exp(2j*np.pi*(gt[:,:,0,None]*t+.5*gt[:,:,1,None]*t*t)+1j*phases[:,:,None])
    clean=(amps[:,:,None]*atoms).sum(1);power=np.mean(abs(clean)**2,axis=1)
    noise=(rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape))*np.sqrt(power[:,None]/(2*10**(snr/10)))
    return clean+noise,gt

class Evaluator:
    def __init__(self,single=False):
        self.b=GPUBackend();self.ls=ChirpLS();self.single=single
        self.net=load_model(L_FRFT_Net_2048 if single else L_FRFT_Net,
                    ROOT/'trained_models'/('best_learn_frft_2048.pth' if single else 'best_learn_frft.pth'))
        self.frftnet=load_model(FRFTNetwork,ROOT/'trained_models/best_frft.pth')
        if single:
            # Exact cubic zoom is linear and separable; precompute its basis.
            self.zy=torch.tensor(zoom(np.eye(201),(1024/201,1),order=3),device='cuda')
            self.zx=torch.tensor(zoom(np.eye(128),(1024/128,1),order=3),device='cuda')
            t=self.ls.t
            self.dechirp=torch.exp(-1j*torch.pi*torch.linspace(-64,64,4096,device='cuda',dtype=torch.float64)[:,None]*t.square())
            p=torch.linspace(.5,1.5,4096,device='cuda',dtype=torch.float64)[:,None]
            ix=torch.arange(-128,128,device='cuda',dtype=torch.float64)[None,:]
            a=p*torch.pi/2
            self.chirp=torch.exp(-1j*torch.pi*torch.tan(a/2)*ix**2/128)
            self.hfft=torch.fft.fft(torch.fft.ifftshift(torch.exp(1j*torch.pi*ix**2/(a.sin()*128)),dim=-1),dim=-1)
            self.factor=torch.exp(-1j*(torch.pi/4-a/2))/a.sin().abs().sqrt()

    def maps_single(self,x):
        b=self.b
        ps=x[b.il]*x[b.ir].conj()*b.valid
        scaled=torch.einsum('iot,it->io',b.scaling,ps)
        h=torch.fft.fftshift(torch.fft.fft2(scaled,s=(4096,4096))).abs()
        yield 'LVD',h/(h.max()+1e-8)
        yield 'RFT',torch.fft.fftshift(torch.fft.fft(x[None,:]*self.dechirp,n=4096,dim=-1),dim=-1).abs().square().float()
        pad=F.pad(x,(64,64))[None,:]*self.chirp
        y=torch.fft.ifft(torch.fft.fft(pad,dim=-1)*self.hfft,dim=-1)*self.chirp
        y=(self.factor*y[:,64:192])
        spec=torch.fft.fft(y,dim=-1)
        # scipy.signal.resample for complex even-length data splits Nyquist.
        padded=torch.zeros((4096,4096),device='cuda',dtype=torch.complex128)
        padded[:,:65]=spec[:,:65];padded[:,-63:]=spec[:,-63:]
        padded[:,64]*=.5;padded[:,-64]=padded[:,64]
        yield 'FRFT',(torch.fft.ifft(padded,dim=-1)*32).abs()

    def network_batch(self,signals):
        x=torch.tensor(np.stack((signals.real,signals.imag),1),device='cuda',dtype=torch.float32)
        # Original Fig.6 uses torch's sample standard deviation.
        x/=x.std(dim=(1,2),keepdim=True,correction=1 if self.single else 0)+1e-6
        with torch.inference_mode():return self.net(x)[:,0]

    def candidates(self,s,h):
        b=self.b;x=b.tensor(s);pred={}
        if self.single:
            pred['L-FRFT']=physical(native_peaks(h),'L-FRFT',h.shape)
            for key,map_value in self.maps_single(x):pred[key]=physical(native_peaks(map_value),key,map_value.shape)
        else:
            coord,_=detect(b.remap(h,'L-FRFT'))
            pred['L-FRFT']=(coord[:,[1,0]]/1023-.5)*[64,256]
            for key,map_value in [('LVD',b.lvd(x)),('RFT',b.rft(x)),('FRFT',b.frft(x))]:
                coord,_=detect(b.remap(map_value,key));pred[key]=(coord[:,[1,0]]/1023-.5)*[64,256]
        z=b.frftnet_input(x);inp=torch.stack((z.real,z.imag),0)[None].float();inp/=inp.abs().max()+1e-10
        with torch.inference_mode():fn=self.frftnet(inp)[0,0]
        if self.single:
            map_value=self.zy@fn.double()@self.zx.T
            pred['FRFT-Net']=physical(native_peaks(map_value),'FRFT-Net',map_value.shape)
        else:
            coord,_=detect(b.remap(fn,'FRFT-Net'));pred['FRFT-Net']=(coord[:,[1,0]]/1023-.5)*[64,256]
        return pred

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['single','pair','verify'],required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--n',type=int,default=500)
    ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    e=Evaluator(single=a.mode!='pair');start=time.monotonic()
    if a.mode=='verify':
        from baseline_methods import LVDMethod,RFTMethod,frft_ozaktas
        from scipy.signal import resample
        from scipy.ndimage import maximum_filter
        rng=np.random.default_rng(19);s=rng.normal(size=128)+1j*rng.normal(size=128)
        evidence={}
        for k,h in e.maps_single(e.b.tensor(s)):
            if k=='LVD':ref=LVDMethod(fft_pad=4096)(s)
            elif k=='RFT':ref=RFTMethod(mu_samples=4096,mu_max=64,fft_pad=4096)(s)
            else:ref=abs(resample(np.stack([frft_ozaktas(s,p) for p in np.linspace(.5,1.5,4096)]),4096,axis=1))
            delta=float(np.max(abs(h.cpu().numpy()-ref)));evidence[k]=delta
            np.testing.assert_allclose(h.cpu().numpy(),ref,rtol=2e-4,atol=2e-4)
        z=rng.random((201,128));actual=(e.zy@e.b.tensor(z)@e.zx.T).cpu().numpy()
        evidence['zoom']=float(abs(actual-zoom(z,(1024/201,1024/128),order=3)).max())
        assert evidence['zoom']<1e-10
        save(out/'verify.json',dict(status='passed',errors=evidence));print('TRANSFORMS_VERIFIED',flush=True);return
    metadata=dict(mode=a.mode,n=a.n,device=torch.cuda.get_device_name(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        source_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        checkpoints={p.name:sha(p) for p in (ROOT/'trained_models').glob('*.pth')},
        matching='Hungarian assignment of normalized distances [f/64,gamma/256], cutoff 0.05',
        pair_success='exactly two detections, both within |df|<min(0.5,df_true/3) and |dg|<2 for frequency sweep; |df|<0.5 and |dg|<min(2,dg_true/3) for rate sweep',
        single_selection='nearest candidate in physical Euclidean distance, cutoff 100, matching submitted Fig.6; additionally score common normalized tolerance 0.05')
    save(out/'meta.json',metadata)
    if a.mode=='single':groups=[dict(tag=f'snr{s:+d}',snr=s) for s in [-15,-10,-5,0,5,10,15,20,30]]
    else:groups=[dict(tag=f'{axis}_{gap:g}_snr{s:+d}',axis=axis,gap=gap,snr=s)
                 for s in [0,10] for axis,grid in [('f',[.25,.5,.75,1.,1.5,2.,3.,4.,6.]),('g',[1.,2.,3.,4.,6.,8.,12.,16.,24.])] for gap in grid]
    if a.limit:groups=groups[:a.limit]
    # A fixed, training-independent Gaussian noise calibration for residual LS.
    cp=out/'ls_calibration.json'
    if cp.exists():tau=json.loads(cp.read_text())['threshold']
    else:
        rng=np.random.default_rng(2026112490);scores=[]
        for _ in range(32):
            noise=rng.normal(size=(64,128))+1j*rng.normal(size=(64,128))
            _,v=e.ls.coarse(e.b.tensor(noise));scores.extend(v.cpu().tolist())
        tau=float(np.quantile(scores,.99,method='higher'))
        save(cp,dict(n=2048,threshold=tau,nominal_initial_false_alarm=.01,scores=scores,
                     scope='noise calibration only; residual stages do not establish global CFAR'))
    for gi,g in enumerate(groups):
        target=out/(g['tag']+'.npz')
        if target.exists():continue
        if a.mode=='single':signals,truth,crb=make_single(a.n,g['snr'],gi)
        else:signals,truth=make_pair(a.n,g['snr'],g['axis'],g['gap'],gi);crb=np.zeros((a.n,2))
        all_preds={};all_stats={};ls_history=[]
        for i in range(0,a.n,4):
            sig=signals[i:i+4];maps=e.network_batch(sig)
            lp,lh=e.ls.estimate(e.b.tensor(sig),known_k=1 if a.mode=='single' else None,threshold=tau,max_components=10)
            ls_history.extend(lh)
            for j,h in enumerate(maps):
                preds=e.candidates(sig[j],h);preds['Iterative LS']=lp[j]
                for key,p in preds.items():
                    all_preds.setdefault(key,[]).append(p);gt=truth[i+j];sc=matching(p,gt)
                    if a.mode=='pair':sc['resolved']=strict_pair(p,gt,g['axis'],g['gap'])
                    else:
                        dist=np.linalg.norm(p-gt[0],axis=1) if len(p) else np.array([])
                        good=bool(len(p) and dist.min()<100)
                        err=p[int(dist.argmin())]-gt[0] if good else np.full(2,np.nan)
                        sc.update(legacy_match=good,legacy_se_f=float(err[0]**2),legacy_se_g=float(err[1]**2))
                    all_stats.setdefault(key,[]).append(sc)
            if (i+4)%100==0:
                progress=dict(group=g['tag'],done=min(i+4,a.n),n=a.n,seconds=time.monotonic()-start)
                save(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        data=dict(signals=signals,truth=truth,crb=crb)
        for key,ps in all_preds.items():
            data[key+'|pred']=np.concatenate(ps) if sum(map(len,ps)) else np.empty((0,2))
            data[key+'|offset']=np.r_[0,np.cumsum([len(p) for p in ps])]
        np.savez_compressed(target,**data)
        save(target.with_suffix('.json'),dict(group=g,n=a.n,stats=all_stats,ls_history=ls_history,sha256=sha(target)))
        print('SAVED',g['tag'],flush=True)
    save(out/'done.json',dict(status='complete',groups=groups,n=a.n,seconds=time.monotonic()-start))

if __name__=='__main__':main()
