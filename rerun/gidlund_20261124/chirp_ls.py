"""Batched CUDA residual pursuit with joint separable nonlinear least squares.

This is a conventional signal-fitting baseline, not a new learned method.
The complex amplitudes are eliminated by least squares. The exact real
variable-projection Jacobian includes both projection and residual terms.
"""
import torch
import numpy as np


class ChirpLS:
    def __init__(self,device='cuda'):
        self.device=device
        self.t=(torch.arange(128,device=device,dtype=torch.float64)-64)/128
        self.gamma=torch.linspace(-64,64,129,device=device,dtype=torch.float64)
        self.dechirp=torch.exp(-1j*torch.pi*self.gamma[:,None]*self.t.square())
        self.frequency=torch.fft.fftshift(torch.fft.fftfreq(512,d=1/128,device=device,dtype=torch.float64))
        self.valid=(self.frequency>=-32)&(self.frequency<=32)
        self.frequency=self.frequency[self.valid]

    def atoms(self,p):
        return torch.exp(2j*torch.pi*(self.t[None,:,None]*p[:,None,:,0]
                        +.5*self.t.square()[None,:,None]*p[:,None,:,1]))

    def evaluate(self,x,p,jacobian=False):
        A=self.atoms(p)
        inv=torch.linalg.pinv(A,rtol=1e-10)
        a=(inv@x[...,None])[...,0]
        r=x-(A@a[...,None])[...,0]
        if not jacobian:return r,a
        factors=torch.stack((2j*torch.pi*self.t,1j*torch.pi*self.t.square()),-1)
        D=(A[...,None]*factors[None,:,None,:]).flatten(2)
        projected=D-A@(inv@D)
        J=-projected*a.repeat_interleave(2,dim=-1)[:,None,:]
        J-=inv.mH.repeat_interleave(2,dim=-1)*(D.conj()*r[...,None]).sum(1)[:,None,:]
        return r,a,J

    def coarse(self,residual):
        s=torch.fft.fftshift(torch.fft.fft(residual[:,None,:]*self.dechirp[None,:,:],n=512,dim=-1),dim=-1)
        power=s[...,self.valid].abs().square()
        val,ix=power.flatten(1).max(1)
        p=torch.stack((self.frequency[ix%len(self.frequency)],self.gamma[ix//len(self.frequency)]),-1)
        score=val/(128*residual.abs().square().sum(1).clamp_min(1e-20))
        return p,score

    def fit(self,x,initial,iterations=30):
        p=initial.clone();lower=torch.tensor([-32.,-64.],device=x.device)
        upper=-lower;counts=torch.zeros(len(x),device=x.device,dtype=torch.int64)
        eye=torch.eye(2*p.shape[1],device=x.device,dtype=torch.float64)[None]
        damping=torch.full((len(x),),1e-3,device=x.device,dtype=torch.float64)
        for _ in range(iterations):
            r,amp,J=self.evaluate(x,p,True);obj=r.abs().square().sum(1)
            H=(J.mH@J).real;g=(J.conj()*r[...,None]).sum(1).real
            diag=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)
            dp=torch.linalg.solve(H+damping[:,None,None]*torch.diag_embed(diag)+eye*1e-12,-g)
            delta=dp.reshape_as(p)
            # Trust-region-sized step prevents crossing several correlation lobes.
            scale=torch.maximum((delta.abs()/torch.tensor([1.,4.],device=x.device)).flatten(1).amax(1),torch.ones_like(obj))
            delta=delta/scale[:,None,None]
            candidate=(p+delta).maximum(lower).minimum(upper)
            nr,_=self.evaluate(x,candidate);new=nr.abs().square().sum(1)
            ok=new<obj
            p=torch.where(ok[:,None,None],candidate,p)
            damping=torch.where(ok,(damping/3).clamp_min(1e-9),(damping*10).clamp_max(1e9))
            counts+=1
            if bool(((delta.abs().flatten(1).amax(1)<1e-7)|(damping>=1e9)).all()):break
        r,amp=self.evaluate(x,p)
        return p,amp,r,counts

    def refine_pair_multistart(self,x,initial):
        """Refine preset pair splits and select by residual, without true parameters."""
        assert initial.shape[1:]==(2,2)
        x=x.to(torch.complex128);mid=initial.mean(1,keepdim=True)
        splits=[[v,0] for v in [.5,1,2,4,8]]+[[0,v] for v in [2,4,8,16,32]]
        starts=[initial]
        lower=torch.tensor([-32.,-64.],device=x.device);upper=-lower
        for split in splits:
            delta=torch.tensor(split,device=x.device,dtype=torch.float64)[None,None,:]
            starts.append(torch.cat([mid-delta/2,mid+delta/2],1).maximum(lower).minimum(upper))
        starts=torch.stack(starts,1);batch=len(x);count=starts.shape[1]
        repeated=x[:,None].expand(-1,count,-1).reshape(batch*count,128)
        p,amp,res,iterations=self.fit(repeated,starts.reshape(batch*count,2,2),iterations=30)
        rss=res.abs().square().sum(1).reshape(batch,count)
        choice=rss.argmin(1);index=torch.arange(batch,device=x.device)*count+choice
        return p[index],amp[index],res[index],iterations[index],choice

    def estimate(self,x,known_k=None,threshold=.14,max_components=10):
        x=x.to(torch.complex128)
        outputs=[None]*len(x);histories=[[] for _ in range(len(x))]
        active=torch.arange(len(x),device=x.device);p=None;r=x
        limit=known_k if known_k is not None else max_components
        for k in range(1,limit+1):
            candidate,score=self.coarse(r)
            take=torch.ones_like(score,dtype=torch.bool) if known_k is not None else score>threshold
            for local in torch.where(~take)[0].tolist():
                ix=int(active[local]);outputs[ix]=np.empty((0,2)) if p is None else p[local].cpu().numpy()
            active=active[take];candidate=candidate[take]
            if not len(active):break
            if p is None:p=candidate[:,None,:]
            else:p=torch.cat((p[take],candidate[:,None,:]),1)
            before=x[active].abs().square().sum(1) if k==1 else r[take].abs().square().sum(1)
            p,amp,r,iterations=self.fit(x[active],p)
            after=r.abs().square().sum(1)
            for j,ix in enumerate(active.tolist()):
                histories[ix].append(dict(k=k,score=float(score[take][j]),rss_before=float(before[j]),rss_after=float(after[j]),iterations=int(iterations[j])))
            if k==limit:
                if known_k==2:
                    p,amp,r,iterations,choice=self.refine_pair_multistart(x[active],p)
                    for j,ix in enumerate(active.tolist()):
                        histories[ix][-1].update(multistart_count=11,
                            selected_start=int(choice[j]),rss_after_multistart=float(r[j].abs().square().sum()))
                for j,ix in enumerate(active.tolist()):outputs[ix]=p[j].cpu().numpy()
        assert all(v is not None for v in outputs)
        return outputs,histories


def verify(out):
    import json
    from pathlib import Path
    torch.set_num_threads(2);s=ChirpLS()
    p=torch.tensor([[[3.13,-12.41],[6.7,8.3]]],device='cuda',dtype=torch.float64)
    amp=torch.tensor([[.8+.3j,-.4+.7j]],device='cuda',dtype=torch.complex128)
    x=(s.atoms(p)@amp[...,None])[...,0]
    q=p+torch.tensor([[[.1,.3],[-.1,-.2]]],device='cuda')
    r,aa,J=s.evaluate(x,q,True);errors=[]
    for j in range(4):
        d=torch.zeros_like(q);d.flatten(1)[:,j]=1e-5
        numeric=(s.evaluate(x,q+d)[0]-s.evaluate(x,q-d)[0])/2e-5
        errors.append(float((numeric-J[:,:,j]).abs().max()))
    assert max(errors)<1e-7,errors
    fit,_,res,it=s.fit(x,q)
    assert float((fit-p).abs().max())<1e-5
    guesses,hist=s.estimate(x,known_k=2)
    from scipy.optimize import linear_sum_assignment
    cost=np.linalg.norm(guesses[0][:,None,:]-p[0].cpu().numpy()[None,:,:],axis=-1)
    i,j=linear_sum_assignment(cost);assert cost[i,j].max()<1e-4,cost
    Path(out).write_text(json.dumps(dict(status='passed',jacobian_max_abs_errors=errors,
        noise_free_max_parameter_error=float(cost[i,j].max()),rss=float(res.abs().square().sum()),
        pursuit_history=hist),indent=2))
    print('LS_VERIFIED',flush=True)

if __name__=='__main__':
    import sys
    verify(sys.argv[1])
