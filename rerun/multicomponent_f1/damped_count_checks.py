"""Descent, differentiation, matched initialization and optimization checks."""
import json
import os
import time
import numpy as np
import torch
from profiled_location import profile
from damped_location import damped_direction,damped_step
from damped_count_model import DampedCountNet
from localization_objective import objective
from frft_set_experiment import state_hash
from set_experiment import batch_data
from pilot import digest,dump


def core_checks(x,p):
    x=x[:4].to(torch.complex128);p=p[:4,:4].double().clone();p[2,1]=p[2,0]
    mask=torch.arange(4,device=x.device)[None]<torch.tensor([1,2,3,4],device=x.device)[:,None]
    geometry=profile(x,p,mask)
    lam=torch.linspace(.002,.05,p.numel(),device=x.device,dtype=p.dtype).reshape_as(p).requires_grad_()
    step,info=damped_direction(geometry,lam,mask)
    H=geometry['curvature'].cpu().numpy();g=geometry['gradient'].cpu().numpy();errors=[]
    for i in range(4):
        matrix=H[i]+np.diag(lam.detach().cpu().numpy()[i].ravel()*np.maximum(np.diag(H[i]),1e-10))+1e-10*np.eye(8)
        direct=np.linalg.solve(matrix,-g[i])
        errors.append(float(np.max(np.abs(direct-info['raw'][i].detach().cpu().numpy()))))
        np.testing.assert_allclose(direct,info['raw'][i].detach().cpu().numpy(),atol=1e-9,rtol=1e-8)
        assert np.linalg.eigvalsh(matrix).min()>0
        assert float(g[i]@direct)<=0
    value=step.square().mean();value.backward();assert torch.isfinite(lam.grad).all()
    assert torch.count_nonzero(lam.grad[~mask])==0
    index=np.unravel_index(int(lam.grad.abs().argmax()),tuple(lam.shape));values=[]
    for eps in (-1e-6,1e-6):
        changed=lam.detach().clone();changed[index]+=eps
        result,_=damped_direction(geometry,changed,mask);values.append(float(result.square().mean()))
    analytic=float(lam.grad[index]);numeric=(values[1]-values[0])/2e-6
    np.testing.assert_allclose(analytic,numeric,atol=1e-7,rtol=1e-3)
    accepted,trace=damped_step(x,p,mask,geometry,lam.detach(),p.new_full((4,),.7))
    after=profile(x,accepted,mask,geometry=False)['cost']
    assert bool((after<=geometry['cost']+1e-12).all())
    transformed=profile(x*2.3*np.exp(1.37j),p,mask)
    transformed_step,_=damped_direction(transformed,lam.detach(),mask)
    torch.testing.assert_close(step,transformed_step,atol=1e-8,rtol=1e-7)
    perm=torch.tensor([2,0,3,1],device=x.device);other=profile(x,p[:,perm],mask[:,perm])
    other_step,_=damped_direction(other,lam.detach()[:,perm],mask[:,perm])
    torch.testing.assert_close(step[:,perm],other_step,atol=1e-8,rtol=1e-7)
    return dict(numpy_linear_solve_max_error=max(errors),SPD_system=True,raw_descent=True,
        padded_damping_gradient_zero=True,duplicate_atoms=True,
        damping_finite_difference=dict(analytic=analytic,numeric=numeric),
        phase_scale_permutation=True,accepted_profile_cost_nonincrease=True)


def verify(a,sources,protocol,predict):
    assert not (a.out/'verification.json').exists()
    receipt=json.loads((a.reference/'core_verification.json').read_text())
    assert receipt['status']=='passed' and receipt['core_sha256']==sources['profiled_location.py']
    train=batch_data(dict(np.load(a.models/'train_queries.npz')));x,p,base,valid,truth,k=[v[:8] for v in train]
    core=core_checks(x,p)
    states={};initial_outputs={};records={}
    ref=json.loads((a.reference/'feedback/initialization.json').read_text())
    for variant in protocol['variants']:
        torch.manual_seed(741701);model=DampedCountNet(variant).cuda()
        states[variant]=state_hash(model);assert states[variant]==ref['full_state_sha256']
        assert sum(v.numel() for v in model.parameters())==421561
        outputs=model(x,p,base,valid);initial_outputs[variant]=[tuple(v.detach().clone() for v in out) for out in outputs]
        loss=objective(outputs,None,truth,k);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
        grads={name:float(v.grad.abs().max()) for name,v in model.named_parameters() if v.grad is not None}
        for name in ['frft.orders','geometry_embedding.0.weight']+['offset.'+str(i)+'.weight' for i in range(4)]:assert grads[name]>0
        with torch.no_grad():
            for layer in model.offset:layer.weight.normal_(0,.005)
            plain=model(x,p,base,valid)[-1];scaled=model(x*2.3*np.exp(1.37j),p,base,valid)[-1]
            order=torch.randperm(32,device='cuda');reordered=model(x,p[:,order],base[:,order],valid[:,order])[-1]
            for u,v in zip(plain,scaled):torch.testing.assert_close(u,v,atol=3e-4,rtol=3e-4)
            for u,v in zip(plain,reordered):torch.testing.assert_close(u,v,atol=0,rtol=0)
        del outputs,loss,plain,scaled,reordered,model
        # Fresh initialization and original first8batches. Discard these pilot
        # weights. This checks the failure mode observed with hard MLP guards.
        torch.manual_seed(741701);model=DampedCountNet(variant).cuda()
        ordinary=[v for name,v in model.named_parameters() if name!='frft.orders']
        optimizer=torch.optim.AdamW([dict(params=ordinary,lr=3e-4,weight_decay=1e-4),dict(params=[model.frft.orders],lr=1e-4,weight_decay=0)])
        rng=torch.Generator(device='cuda').manual_seed(741702);order=torch.randperm(len(train[0]),device='cuda',generator=rng)
        pilot=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        for step,ix in enumerate(order[:512].split(64)):
            optimizer.zero_grad(set_to_none=True);model.training_guard_counts.zero_()
            xx,pp,bb,vv,tt,kk=[v[ix] for v in train]
            value=objective(model(xx,pp,bb,vv),None,tt,kk);value.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            maxima=[float(layer.weight.grad.abs().max()) for layer in model.offset]
            assert torch.isfinite(value) and torch.isfinite(norm) and all(v>0 for v in maxima)
            assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            pilot.append(dict(step=step+1,loss=float(value),gradient_norm=float(norm),offset_gradient_max=maxima,
                choices=model.training_guard_counts.cpu().tolist()))
            optimizer.step()
            with torch.no_grad():model.frft.orders.clamp_(.25,1.75)
        torch.cuda.synchronize()
        records[variant]=dict(finite_all_gradients=True,phase_scale_rank_permutation=True,pilot_updates=pilot,
            batch64_seconds=(time.monotonic()-started)/8,peak_memory_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(dict(variant=variant,verification=records[variant])),flush=True)
        del model,optimizer,value
    for one,two in zip(initial_outputs['uniform'],initial_outputs['coordinate']):
        for u,v in zip(one,two):torch.testing.assert_close(u,v,atol=0,rtol=0)
    assert len(set(states.values()))==1
    result=dict(status='passed',sources=sources,protocol=protocol,core=core,parameters=421561,
        identical_initial_state_sha256=states['uniform'],initial_outputs_exact=True,
        optimization_pilot_weights_discarded=True,variants=records,
        data_sha256={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')},gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json',result);print('VERIFICATION_PASSED',flush=True)
