"""Same-data, same-budget two-control joint lag/FrFT set experiment."""
from pathlib import Path
import argparse,hashlib,json,os,time
import numpy as np
import torch
from lag_set_model import LagSetNet
from frft_set_model import FrFTSetNet
from frft_set_experiment import source_hashes,state_hash
from conditional_set import conditional_loss
from conditional_residual import predict,score_predictions
from set_experiment import batch_data
from pilot import dump,digest


def protocol():return json.loads(Path(__file__).with_name('lag_set_protocol.json').read_text())


def sources():
    return dict(source_hashes(),**{name:digest(Path(__file__).with_name(name)) for name in
        ('lag_set_model.py','lag_set_experiment.py','lag_set_protocol.json','symmetric_lag_geometry.py','pilot.py')})


def verify(a):
    tensors=batch_data(dict(np.load(a.models/'validation_queries.npz')))
    x,p,base,valid,truth,k=[v[:2] for v in tensors]
    torch.manual_seed(741701);old=FrFTSetNet().cuda()
    torch.manual_seed(741701);model=LagSetNet('complex').cuda()
    torch.manual_seed(741701);control=LagSetNet('energy').cuda()
    assert state_hash(model)==state_hash(control)
    for name,value in old.state_dict().items():torch.testing.assert_close(value,model.state_dict()[name],atol=0,rtol=0)
    model.lag_enabled=False
    with torch.no_grad():
        for left,right in zip(old(x,p,base,valid)[-1],model(x,p,base,valid)[-1]):torch.testing.assert_close(left,right,atol=0,rtol=0)
    model.lag_enabled=True;loss=conditional_loss(model(x,p,base,valid),valid,truth,k);loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    phasegrad=float(model.lag.encoder[0].weight.grad[:,:2].abs().max());assert phasegrad>1e-8
    gt=model.lag.encoder[0].weight.grad;ix=np.unravel_index(int(gt.abs().argmax()),tuple(gt.shape));analytic=float(gt[ix])
    weight=model.lag.encoder[0].weight;value=float(weight[ix]);values=[]
    with torch.no_grad():
        for delta in (-.001,.001):
            weight[ix]=value+delta;values.append(float(conditional_loss(model(x,p,base,valid),valid,truth,k)))
        weight[ix]=value
        for layer in model.offset:layer.weight.normal_(0,.01)
        model.eval();out=model(x,p,base,valid)[-1];scaled=model(x*2.3*np.exp(1.37j),p,base,valid)[-1]
        perm=torch.randperm(32,device='cuda');permuted=model(x,p[:,perm],base[:,perm],valid[:,perm])[-1]
        for left,right in zip(out,scaled):torch.testing.assert_close(left,right,atol=1e-4,rtol=1e-4)
        for j in (0,1):torch.testing.assert_close(out[j][:,perm],permuted[j],atol=1e-4,rtol=1e-4)
        torch.testing.assert_close(out[2],permuted[2],atol=1e-4,rtol=1e-4)
    numerical=(values[1]-values[0])/.002;np.testing.assert_allclose(analytic,numerical,atol=.002,rtol=.06)
    del old,control,loss
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model.train();x,p,base,valid,truth,k=[v[:64] for v in tensors]
    torch.cuda.synchronize();started=time.monotonic()
    loss=conditional_loss(model(x,p,base,valid),valid,truth,k);loss.backward();torch.cuda.synchronize()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    report=dict(status='passed',sources=sources(),parameters=sum(v.numel() for v in model.parameters()),
        identical_initial_states=True,original_shared_weights_unchanged=True,disabled_branch_matches_original=True,
        finite_gradients=True,phase_channel_gradient=phasegrad,finite_difference=dict(analytic=analytic,numerical=numerical),
        phase_scale_permutation_checks=True,batch64_seconds=time.monotonic()-started,
        peak_memory_bytes=torch.cuda.max_memory_allocated(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    dump(a.out/'verification.json',report);print(json.dumps(report,indent=2),flush=True)


def train(a):
    checks=json.loads((a.out/'verification.json').read_text());assert checks['status']=='passed' and checks['sources']==sources()
    raw=[dict(np.load(a.models/(s+'_queries.npz'))) for s in ('train','validation')]
    training,validation=[batch_data(d) for d in raw];settings=protocol()['training']
    target=a.out/a.variant;target.mkdir(exist_ok=True);assert not (target/'model.pth').exists(),'Preserve weights'
    torch.manual_seed(settings['initialization']);model=LagSetNet(a.variant).cuda()
    init=dict(full_state_sha256=state_hash(model),sources=sources(),protocol=protocol(),variant=a.variant,
        parameters=sum(v.numel() for v in model.parameters()),data_sha256={s:digest(a.models/(s+'_queries.npz')) for s in ('train','validation')})
    dump(target/'initialization.json',init)
    ordinary=[v for name,v in model.named_parameters() if name!='frft.orders']
    optimizer=torch.optim.AdamW([dict(params=ordinary,lr=settings['learning_rate'],weight_decay=settings['weight_decay']),
        dict(params=[model.frft.orders],lr=settings['order_learning_rate'],weight_decay=0)])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40,eta_min=settings['minimum_learning_rate'])
    generator=torch.Generator(device='cuda').manual_seed(settings['batch_seed'])
    reference=json.loads((a.models/'learned/history.json').read_text());history=[];best=float('inf');started=time.monotonic()
    for epoch in range(40):
        model.train();total=0.;order=torch.randperm(len(training[0]),device='cuda',generator=generator)
        batch_hash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest();assert batch_hash==reference[epoch]['batch_sha256']
        for ix in order.split(settings['batch_size']):
            x,p,base,valid,truth,k=[v[ix] for v in training]
            loss=conditional_loss(model(x,p,base,valid),valid,truth,k);assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(norm)
            optimizer.step()
            with torch.no_grad():model.frft.orders.clamp_(.25,1.75)
            total+=float(loss)*len(ix)
        schedule.step();_,_,_,vl=predict(model,validation)
        row=dict(epoch=epoch+1,train_loss=total/len(training[0]),validation_loss=vl,batch_sha256=batch_hash,seconds=time.monotonic()-started)
        history.append(row);dump(target/'history.json',history);print(json.dumps(row),flush=True)
        if vl<best:
            best=vl;torch.save(dict(model=model.state_dict(),epoch=epoch+1,validation_loss=vl,sources=sources(),initialization=init),target/'model.pth')
    checkpoint=torch.load(target/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['model'])
    p,q,pi,loss=predict(model,validation);metrics,rows,masks,confidence=score_predictions(raw[1],p,q,pi)
    np.savez_compressed(target/'validation_predictions.npz',parameters=p,quality=q,cardinality=pi,confidence=confidence,
        valid=raw[1]['valid'],micro_selected=masks['micro'],micro_counts=rows['micro'])
    dump(target/'validation_summary.json',dict(status='complete',metrics=metrics,epoch=checkpoint['epoch'],loss=loss,checkpoint_sha256=digest(target/'model.pth')))
    dump(target/'done.json',dict(status='complete',sources=sources(),seconds=time.monotonic()-started,gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print('COMPLETE',a.variant,json.dumps(metrics['micro']),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['verify','train'],required=True)
    ap.add_argument('--variant',choices=['energy','complex'],default='complex')
    ap.add_argument('--models',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    (verify if a.mode=='verify' else train)(a)


if __name__=='__main__':main()
