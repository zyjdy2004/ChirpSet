"""CUDA execution of the existing comparison protocol, with numerical parity tests.

No estimator changes: cubic LVD scaling is a precomputed linear operator;
the legacy FRFT-Net preprocessing is preserved for its trained checkpoint.
"""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import make_interp_spline

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'Figs_and_Tables')]


class GPUBackend:
    def __init__(self, device='cuda'):
        from model import _get_dfrft_evecs, _dfrft_index
        self.device = device
        self.U = torch.as_tensor(_get_dfrft_evecs(128, 2).double().numpy(), device=device).to(torch.complex128)
        kv = _dfrft_index(128).double().numpy()
        self.ph = self.tensor(np.exp(-.5j*np.pi*np.linspace(.5,1.5,256)[:,None]*kv))
        t = (np.arange(128)-64)/128
        self.dechirp = self.tensor(np.exp(-1j*np.pi*np.linspace(-128,128,512)[:,None]*t**2))
        self.dechirp_dense = self.tensor(np.exp(-1j*np.pi*np.linspace(-128,128,1024)[:,None]*t**2))
        # Not-a-knot cubic interpolation equals splrep(..., s=0, k=3).
        basis = make_interp_spline(t, np.eye(128), k=3, axis=0)
        mat = np.zeros((128,128,128))
        for i in range(1,128):
            query = t/(i/64.)
            mat[i] = basis(query)
            mat[i,(query<t[0]) | (query>t[-1])] = 0
        self.scaling = self.tensor(mat).to(torch.complex128)
        n = np.arange(128)[None,:]; lag = np.arange(128)[:,None]
        self.il = self.tensor(np.clip(n+lag,0,127)).long()
        self.ir = self.tensor(np.clip(n-lag,0,127)).long()
        self.valid = self.tensor((n+lag<128)&(n-lag>=0))
        a = np.linspace(.5,1.5,201)[:,None]*np.pi/2
        idx = np.arange(-128,128)[None,:]
        self.chirp = self.tensor(np.exp(-1j*np.pi*np.tan(a/2)*idx**2/128))
        h = self.tensor(np.exp(1j*np.pi*idx**2/(np.sin(a)*128)))
        self.hfft = torch.fft.fft(torch.fft.ifftshift(h,dim=-1),dim=-1)
        self.factor = self.tensor(np.exp(-1j*(np.pi/4-a/2))/np.sqrt(np.abs(np.sin(a))))
        grid = np.linspace(-.5,.5,1024)
        fn,gn = np.meshgrid(grid,grid)
        p = 1+2/np.pi*np.arctan(gn*2)
        self.coords = {
            'LVD': np.array([64+128*fn,64+256*gn]),
            'RFT': np.array([(gn+.5)*511,64+64*fn]),
            'FRFT': np.array([(p-.5)*255,64+64*fn*np.sin(p*np.pi/2)]),
            'FRFT-Net': np.array([(p-.5)*200,(fn*.5+.5)*127]),
            'L-FRFT': np.array([(p-.5)*1023,(fn*.5+.5)*1023]),
            'RFT-dense': np.array([(gn+.5)*1023,512+512*fn]),
            'LVD-dense': np.array([512+1024*fn,512+2048*gn]),
        }
        shapes={'LVD':(128,128),'RFT':(512,128),'FRFT':(256,128),'FRFT-Net':(201,128),'L-FRFT':(1024,1024)}
        shapes.update({'RFT-dense':(1024,1024),'LVD-dense':(1024,1024)})
        self.grids={};self.inside={}
        for k,c in self.coords.items():
            h,w=shapes[k]
            self.grids[k]=self.tensor(np.stack([2*c[1]/(w-1)-1,2*c[0]/(h-1)-1],-1)).unsqueeze(0)
            self.inside[k]=self.tensor((c[0]>=0)&(c[0]<=h-1)&(c[1]>=0)&(c[1]<=w-1))

    def tensor(self,a):
        return torch.as_tensor(a,device=self.device)

    def lvd(self,x,dense=False):
        ps=x[self.il]*x[self.ir].conj()*self.valid
        scaled=torch.einsum('iot,it->io',self.scaling,ps)
        out=torch.fft.fftshift(torch.fft.fft2(scaled,s=(1024,1024) if dense else None)).abs()
        return out/(out.max()+1e-8)

    def rft(self,x,dense=False):
        # Original implementation stores the powers as float32.
        return torch.fft.fftshift(torch.fft.fft(x[None,:]*(self.dechirp_dense if dense else self.dechirp),n=1024 if dense else 128,dim=-1),dim=-1).abs().square().float()

    def frft(self,x):
        z=torch.fft.ifftshift(x)@self.U
        return torch.fft.fftshift((z[None,:]*self.ph)@self.U.T,dim=-1).abs()

    def frftnet_input(self,x):
        # This is the checkpoint's exact archived preprocessing, not a claim
        # that it equals the verified sinc-interpolated fast FrFT algorithm.
        pad=F.pad(x,(64,64))[None,:]*self.chirp
        y=torch.fft.ifft(torch.fft.fft(pad,dim=-1)*self.hfft,dim=-1)*self.chirp
        y=self.factor*y[:,64:192]
        y[100]=torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(x)))/np.sqrt(128)
        return y

    def remap(self,native,method):
        h=F.grid_sample(native.double()[None,None],self.grids[method],mode='bilinear',align_corners=True)[0,0]
        return h*self.inside[method]


def box_mean(h,r):
    """Separable box mean, scipy ndimage's half-sample symmetric reflect."""
    z=h
    for axis in (0,1):
        n=z.shape[axis]
        idx=torch.arange(-r,n+r,device=h.device)%(2*n)
        idx=torch.where(idx<n,idx,2*n-1-idx)
        a=z.index_select(axis,idx)
        zero=torch.zeros_like(a.narrow(axis,0,1))
        cum=torch.cat([zero,a.cumsum(axis)],dim=axis)
        z=(cum.narrow(axis,2*r+1,n)-cum.narrow(axis,0,n))/(2*r+1)
    return z


def normalize(h):
    return (h-h.min())/(h.max()-h.min()+1e-10)


def threshold(h):
    from scipy.stats import norm
    idx=int(h.argmax());r,c=divmod(idx,h.shape[1])
    if float(h[r,c])<.1:
        sigma=3.
    else:
        ix=torch.nonzero(h[r]>=.5*h[r,c]).flatten()
        iy=torch.nonzero(h[:,c]>=.5*h[r,c]).flatten()
        wx=float(ix[-1]-ix[0]) if len(ix)>1 else 6.
        wy=float(iy[-1]-iy[0]) if len(iy)>1 else 6.
        sigma=float(np.clip(max(wx,wy)/2.355,1,30))
    guard=max(int(np.ceil(3*sigma)),2);train=max(int(np.ceil(10*sigma)),guard+3)
    ns=(2*guard+1)**2;nl=(2*train+1)**2
    mu=(box_mean(h,train)*nl-box_mean(h,guard)*ns)/(nl-ns)
    sq=h.square()
    var=((box_mean(sq,train)*nl-box_mean(sq,guard)*ns)/(nl-ns)-mu.square()).clamp_min(0)
    return (mu+float(norm.ppf(.999))*var.sqrt()).clamp_min(.05)


def detect(h):
    h=normalize(h.double())
    mx=F.max_pool2d(F.pad(h[None,None],(5,4,5,4),mode='replicate'),10,stride=1)[0,0]
    lm=(h==mx)&(h>threshold(h))
    lm[:20]=False;lm[-20:]=False;lm[:,:20]=False;lm[:,-20:]=False
    return torch.nonzero(lm).cpu().numpy(),h


def score_set(pred,truth,c=.05):
    """GOSPA(p=2,alpha=2) squared / K; no true K used by detector.

    Both coordinates are normalized physical parameters [f/64,gamma/256].
    Return joint PMSE, f contribution, gamma contribution, localization,
    missed penalty, false penalty, TP, FP, FN, conditional SE_f, SE_gamma.
    The per-axis penalties split the joint cardinality penalty equally.
    """
    from scipy.optimize import linear_sum_assignment
    pred=np.asarray(pred).reshape(-1,2);truth=np.asarray(truth).reshape(-1,2)
    k=len(truth);m=len(pred)
    if not k:raise ValueError('Per-target risk requires at least one true target')
    sf=sg=0.;tp=0
    if m:
        d=(pred[:,None]-truth[None,:])**2
        sq=d.sum(-1);ri,ci=linear_sum_assignment(np.minimum(sq,c*c))
        ok=sq[ri,ci]<c*c
        ds=d[ri[ok],ci[ok]];tp=int(ok.sum())
        sf,sg=ds.sum(0) if tp else (0.,0.)
    fn=k-tp;fp=m-tp
    pm=fn*c*c/2;pf=fp*c*c/2
    return np.array([(sf+sg+pm+pf)/k,(sf+(pm+pf)/2)/k,(sg+(pm+pf)/2)/k,
                     (sf+sg)/k,pm/k,pf/k,tp,fp,fn,sf,sg],float)


def verify(out):
    import json
    from scipy.ndimage import map_coordinates,maximum_filter
    from baseline_methods import LVDMethod,RFTMethod,frft_ozaktas
    from detection_utils import cfar_threshold_2d
    torch.set_num_threads(1)
    b=GPUBackend();rng=np.random.RandomState(2026111800)
    evidence=[]
    for k in (1,5):
        from gen_data_unified import SharedSignalGenerator
        np.random.seed(2026111800+k);g=SharedSignalGenerator()
        p=g.generate_sample_params(k);s=g.generate_signal(p['f_params'],p['gamma_params'],p['A_params'],10)
        x=b.tensor(s)
        cpu={'LVD':LVDMethod()(s),'RFT':RFTMethod()(s)}
        cpu.update({'LVD-dense':LVDMethod(fft_pad=1024)(s),'RFT-dense':RFTMethod(mu_samples=1024,fft_pad=1024)(s)})
        u=b.U.cpu().numpy();ph=b.ph.cpu().numpy()
        cpu['FRFT']=abs(np.fft.fftshift(((np.fft.ifftshift(s)@u)[None,:]*ph)@u.T,axes=-1))
        gpu={'LVD':b.lvd(x),'RFT':b.rft(x),'FRFT':b.frft(x)}
        gpu.update({'LVD-dense':b.lvd(x,True),'RFT-dense':b.rft(x,True)})
        spec=np.stack([frft_ozaktas(s,p) for p in np.linspace(.5,1.5,201)])
        err=float(np.max(abs(spec-b.frftnet_input(x).cpu().numpy())))
        assert err<1e-9,err
        for method in cpu:
            actual=gpu[method].cpu().numpy()
            delta=float(np.max(abs(actual-cpu[method])))
            assert np.allclose(actual,cpu[method],atol=1e-7,rtol=1e-6),(method,delta)
            hc=map_coordinates(cpu[method],b.coords[method],order=1,mode='constant',cval=0.)
            hg=b.remap(gpu[method],method)
            assert np.allclose(hc,hg.cpu().numpy(),atol=1e-3,rtol=1e-6),method
            nc=(hc-hc.min())/(hc.max()-hc.min()+1e-10)
            # float32 interpolation in the legacy RFT path can move a threshold
            # at rounding precision. Compare detectors on exactly identical maps.
            hn=b.tensor(nc.astype(np.float64))
            tc=cfar_threshold_2d(nc)
            tg=threshold(hn).cpu().numpy()
            terr=float(np.max(abs(tc-tg)))
            assert terr<2e-6,(method,terr)
            mc=(nc==maximum_filter(nc,size=10))&(nc>tc)
            mc[:20]=False;mc[-20:]=False;mc[:,:20]=False;mc[:,-20:]=False
            pg,_=detect(b.tensor(hc.astype(np.float64)))
            assert np.array_equal(np.argwhere(mc),pg),(method,'peaks')
            evidence.append(dict(k=k,method=method,native_max_abs_error=delta,threshold_max_abs_error=terr,peaks=len(pg),preprocessing_max_abs_error=err))
    gt=np.array([[0.,0.],[.2,.1]])
    assert score_set(gt,gt)[0]==0
    assert np.isclose(score_set([],gt)[0],.05**2/2)
    assert np.isclose(score_set(np.vstack([gt,[.4,.4]]),gt)[0],.05**2/4)
    assert np.isclose(score_set([[.4,.4],[.4,-.4]],gt)[0],.05**2)
    assert np.allclose(score_set(gt[::-1],gt),score_set(gt,gt))
    Path(out).write_text(json.dumps(dict(status='passed',tests=evidence,metric_tests='identity, empty, false target, distant equal cardinality, permutation'),indent=2))
    print('GPU_PARITY_PASSED',flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
