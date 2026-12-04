"""Bounded from-scratch count-state architecture experiment."""
from pathlib import Path
import argparse, hashlib, json, os, time
import numpy as np
import torch
from count_branch_model import CountBranchNet, branch_loss, masked_fractional_features
from frft_set_experiment import source_hashes, state_hash
from conditional_residual import residual_features
from set_experiment import batch_data
from pilot import dump, digest


def protocol(): return json.loads(Path(__file__).with_name('count_branch_protocol.json').read_text())


def sources():
    return dict(source_hashes(), **{name:digest(Path(__file__).with_name(name)) for name in
        ('count_branch_model.py','count_branch_experiment.py','count_branch_protocol.json','pilot.py')})


@torch.no_grad()
def predict(model, data):
    model.eval(); ps=[]; qs=[]; pis=[]; total=0.
    for first in range(0,len(data[0]),16):
        x,p,base,valid,truth,k=[v[first:first+16] for v in data]
        out=model(x,p,base,valid)
        total+=float(branch_loss(out,truth,k))*len(x)
        ps.append(out[-1][0].cpu().numpy());qs.append(out[-1][1].cpu().numpy())
        pis.append(out[-1][2].softmax(-1).cpu().numpy())
    return np.concatenate(ps),np.concatenate(qs),np.concatenate(pis),total/len(data[0])


def verify(a):
    tensors=batch_data(dict(np.load(a.models/'validation_queries.npz')))
    x,p,base,valid,truth,k=[v[:2] for v in tensors]
    torch.manual_seed(741701);model=CountBranchNet('conditional').cuda()
    torch.manual_seed(741701);control=CountBranchNet('shared').cuda()
    assert state_hash(model)==state_hash(control)
    model.eval();control.eval()
    with torch.no_grad():
        out=model(x,p,base,valid);other=control(x,p,base,valid)
        for left,right in zip(out[-1],other[-1]):torch.testing.assert_close(left,right,atol=3e-5,rtol=3e-5)
    # Independent unpadded amplitude fits for all ten branch sizes.
    errors=[]
    for number in range(1,11):
        mask=torch.arange(10,device=x.device)[None].expand(len(x),-1)<number
        wave,gram,part,atoms,amp=residual_features(x,p[:,:10],mask,True)
        for i in range(len(x)):
            A=atoms[i,:number].detach().cpu().numpy().astype(complex)
            xn=(x[i]/x[i].abs().square().sum().sqrt()).cpu().numpy()
            fit=np.linalg.solve(A.conj()@A.T+.05*np.eye(number),A.conj()@xn)
            errors.append(float(np.max(np.abs(fit-amp[i,:number].detach().cpu().numpy()))))
            np.testing.assert_allclose(amp[i,:number].detach().cpu().numpy(),fit,atol=2e-5,rtol=2e-5)
        assert torch.count_nonzero(amp[:,number:])==0
        assert torch.count_nonzero(atoms[:,number:])==0
        v=p[:,:10].clone().requires_grad_()
        f,_=residual_features(x,v,mask);f.square().sum().backward()
        assert torch.count_nonzero(v.grad[:,number:])==0
    with torch.no_grad():
        _,_,partial,atoms,amp=residual_features(x,p,valid,True)
        phase,order=model.frft.kernel();observed=model.frft.transform(x/x.abs().square().sum(-1,keepdim=True).sqrt(),phase)
        c=(atoms.conj()*partial).sum(-1);ref=c.conj()/c.abs().clamp_min(1e-6)
        old=model.frft.query_features(observed,atoms,amp,ref,phase,order)
        safe=masked_fractional_features(model.frft,observed,atoms,amp,ref,phase,order)
        torch.testing.assert_close(old,safe,atol=0,rtol=0)
    loss=branch_loss(model(x,p,base,valid),truth,k);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    assert model.frft.orders.grad.abs().max()>0 and model.offset[-1].weight.grad.abs().max()>0
    w=model.condition[0].weight;g=w.grad
    index=np.unravel_index(int(g.abs().argmax()),tuple(g.shape));analytic=float(g[index]);original=float(w[index]);values=[]
    with torch.no_grad():
        for step in (-.002,.002):
            w[index]=original+step;values.append(float(branch_loss(model(x,p,base,valid),truth,k)))
        w[index]=original
    numeric=(values[1]-values[0])/.004
    np.testing.assert_allclose(analytic,numeric,atol=.001,rtol=.08)
    with torch.no_grad():
        for layer in model.offset:layer.weight.normal_(0,.01)
        control.load_state_dict(model.state_dict())
        out=model(x,p,base,valid)[-1];scaled=model(x*2.3*np.exp(1.37j),p,base,valid)[-1]
        perm=torch.randperm(32,device='cuda');reordered=model(x,p[:,perm],base[:,perm],valid[:,perm])[-1]
        for left,right in zip(out,scaled):torch.testing.assert_close(left,right,atol=2e-4,rtol=2e-4)
        for left,right in zip(out,reordered):torch.testing.assert_close(left,right,atol=0,rtol=0)
        tied=control(x,p,base,valid)[-1][0]
        for j in range(10):
            for branch in range(j,10):torch.testing.assert_close(tied[:,branch,j],tied[:,9,j],atol=0,rtol=0)
        difference=float((out[0]-tied).abs().max());assert difference>1e-4
    del control,out,other,loss
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    x,p,base,valid,truth,k=[v[:64] for v in tensors]
    torch.cuda.synchronize();started=time.monotonic()
    loss=branch_loss(model(x,p,base,valid),truth,k);loss.backward();torch.cuda.synchronize()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    report=dict(status='passed',sources=sources(),parameters=sum(v.numel() for v in model.parameters()),
        identical_initial_states=True,initial_outputs_equal=True,unpadded_fractional_features_unchanged=True,active_amplitude_max_error=max(errors),
        padded_atoms_amplitude_and_position_gradient_zero=True,finite_gradients=True,
        finite_difference=dict(analytic=analytic,numeric=numeric),phase_scale_permutation_checks=True,
        tied_locations_equal=True,conditional_state_difference=difference,batch64_seconds=time.monotonic()-started,
        peak_memory_bytes=torch.cuda.max_memory_allocated(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json',report);print(json.dumps(report,indent=2),flush=True)


def train(a):
    check=json.loads((a.out/'verification.json').read_text());assert check['status']=='passed' and check['sources']==sources()
    data=[batch_data(dict(np.load(a.models/(s+'_queries.npz')))) for s in ('train','validation')]
    training,validation=data;settings=protocol()['training'];target=a.out/a.variant
    target.mkdir(exist_ok=True);assert not (target/'model.pth').exists(),'Preserve trained weights'
    torch.manual_seed(settings['initialization']);model=CountBranchNet(a.variant).cuda()
    init=dict(full_state_sha256=state_hash(model),sources=sources(),protocol=protocol(),variant=a.variant,
        parameters=sum(v.numel() for v in model.parameters()),data_sha256={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')})
    dump(target/'initialization.json',init)
    ordinary=[v for name,v in model.named_parameters() if name!='frft.orders']
    optimizer=torch.optim.AdamW([dict(params=ordinary,lr=settings['learning_rate'],weight_decay=settings['weight_decay']),
        dict(params=[model.frft.orders],lr=settings['order_learning_rate'],weight_decay=0)])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40,eta_min=settings['minimum_learning_rate'])
    generator=torch.Generator(device='cuda').manual_seed(settings['batch_seed'])
    reference=json.loads((a.models/'learned/history.json').read_text());history=[];best=float('inf');started=time.monotonic()
    for epoch in range(40):
        model.train();total=0.;order=torch.randperm(len(training[0]),device='cuda',generator=generator)
        batch_hash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest();assert batch_hash==reference[epoch]['batch_sha256']
        for full in order.split(settings['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            for ix in full.split(settings['microbatch']):
                x,p,base,valid,truth,k=[v[ix] for v in training]
                loss=branch_loss(model(x,p,base,valid),truth,k);assert torch.isfinite(loss)
                (loss*len(ix)/len(full)).backward();total+=float(loss)*len(ix)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(norm)
            optimizer.step()
            with torch.no_grad():model.frft.orders.clamp_(.25,1.75)
        scheduler.step();_,_,_,vl=predict(model,validation)
        row=dict(epoch=epoch+1,train_loss=total/len(training[0]),validation_loss=vl,batch_sha256=batch_hash,seconds=time.monotonic()-started)
        history.append(row);dump(target/'history.json',history);print(json.dumps(row),flush=True)
        if vl<best:
            best=vl;torch.save(dict(model=model.state_dict(),epoch=epoch+1,validation_loss=vl,sources=sources(),initialization=init),target/'model.pth')
    record=torch.load(target/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(record['model'])
    p,q,pi,vl=predict(model,validation)
    np.savez_compressed(target/'validation_predictions.npz',parameters=p,quality=q,cardinality=pi)
    dump(target/'done.json',dict(status='complete',sources=sources(),seconds=time.monotonic()-started,
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),epoch=record['epoch'],validation_loss=vl,checkpoint_sha256=digest(target/'model.pth')))
    print('COMPLETE',a.variant,json.dumps(dict(epoch=record['epoch'],validation_loss=vl)),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['verify','train'],required=True)
    ap.add_argument('--variant',choices=['shared','conditional'],default='conditional')
    ap.add_argument('--models',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    (verify if a.mode=='verify' else train)(a)


if __name__=='__main__':main()
