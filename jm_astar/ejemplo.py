"""Prueba de integración en la MLP de 50,826 parámetros. Sin elegir tasas en prueba."""
from .estudio import data, batches, argparse, math
import torch
import torch.nn.functional as F
from .torch_opt import JMProMoAStar
from torch import nn
import time


def ejecutar(device='cpu',width=256):
    torch.set_num_threads(1)
    torch.manual_seed(917)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError("No se detectó CUDA")
    torch.backends.cuda.matmul.allow_tf32=False
    model=nn.Sequential(nn.Linear(64,width),nn.Tanh(),nn.Linear(width,width//2),
                        nn.Tanh(),nn.Linear(width//2,10)).to(device)
    opt=JMProMoAStar(model,lr=.1)
    ds,_=data('Digits-MLP',0)
    def tensors(b):
        return (torch.as_tensor(b[0],dtype=torch.float32,device=device),
                torch.as_tensor(b[1],dtype=torch.long,device=device))
    steps=120
    raw,probes=batches(ds[0],917,steps)
    bs=[tensors(b) for b in raw]
    probes={i:tensors(b) for i,b in probes.items()}
    def lr(t):
        return .05*(1+math.cos(math.pi*t/steps))
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    t=plans=expanded=full=0
    while t<steps:
        opt.param_groups[0]['lr']=lr(t)
        x,y=bs[t]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x),y).backward()
        if t in probes and t+1<steps:
            info=opt.step_pair(bs[t+1],probes[t],next_lr=lr(t+1))
            plans+=1
            expanded+=info['expanded']
            full+=info['completed']
            t+=2
        else:
            opt.step()
            t+=1
    if device=='cuda':
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
    x,y=tensors(ds[1])
    with torch.no_grad():
        scores=model(x)
        ce=float(F.cross_entropy(scores,y))
        acc=float((scores.argmax(1)==y).double().mean())
    assert math.isfinite(ce) and plans==6
    print(dict(device=device,parameters=sum(p.numel() for p in model.parameters()),
               steps=t,plans=plans,expanded=expanded,complete=full,val_ce=ce,
               val_acc=acc,seconds=seconds,peak_MiB=peak))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--width',type=int,default=256)
    args=p.parse_args()
    ejecutar(args.device,args.width)
