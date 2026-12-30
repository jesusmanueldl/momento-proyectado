"""Piloto en CPU o CUDA. python -m validacion51.ensayo --device cuda"""
from experimento import data, batches, np, MULT, WD, argparse, math, heapq, Path, save
import time
import platform
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
from .torch_jm import JMProMoTorch, directions

METHODS=('AdamW','Nesterov','4.1','5.0','5.1','Inmediata','Astar')


def network(width):
    return nn.Sequential(nn.Linear(64,width),nn.Tanh(),
                         nn.Linear(width,width//2),nn.Tanh(),nn.Linear(width//2,10))


def plan(model,opt,b2,probe,lr,lr2,mode):
    """Usa una MLP determinista sin buffers. No modifica el estado al simular."""
    named=list(model.named_parameters())
    ps=[p for _,p in named]
    sizes=[p.numel() for p in ps]
    p=nn.utils.parameters_to_vector(ps).detach()
    g=nn.utils.parameters_to_vector([z.grad for z in ps])
    state=opt.state[ps[0]]
    v=state['v'] if 'v' in state else torch.zeros_like(p)
    d,v1=directions(g,v,opt.sizes,.9,True)
    def losses(w,b):
        weights={k:t.view_as(param) for (k,param),t in zip(named,w.split(sizes))}
        return F.cross_entropy(functional_call(model,weights,(b[0],)),b[1],reduction='none')
    def first(i):
        return (1-WD*lr*MULT[i])*p-lr*MULT[i]*d
    def second(i):
        w=first(i).requires_grad_()
        grad,=torch.autograd.grad(losses(w,b2).mean(),w)
        d2,_=directions(grad,v1,opt.sizes,.9,True)
        return w.detach(),d2
    def candidate(w,d2,j):
        return (1-WD*lr2*MULT[j])*w-lr2*MULT[j]*d2
    values=torch.stack([losses(first(i),probe) for i in range(3)])
    costs=values.mean(1).tolist()
    greedy=min(range(3),key=costs.__getitem__)
    if mode=='Inmediata':
        return greedy,costs[greedy],greedy
    n=probe[1].numel()
    best=float('inf')
    if mode=='Enumerar':
        for i in range(3):
            w,d2=second(i)
            for j in range(3):
                cost=costs[i]+losses(candidate(w,d2,j),probe).mean().item()
                if cost<best:
                    best,winner=cost,i
        return winner,best,greedy
    queue=[(c,i,-1) for i,c in enumerate(costs)]
    heapq.heapify(queue)
    cache={}
    while queue:
        bound,i,j=heapq.heappop(queue)
        if bound>best:
            break
        if j<0:
            w,d2=second(i)
            idx=values[i].argsort(descending=True,stable=True)
            top=tuple(a[idx[:n//2]] for a in probe)
            rest=tuple(a[idx[n//2:]] for a in probe)
            cache[i]=w,d2,rest
            for j in range(3):
                partial=losses(candidate(w,d2,j),top).sum().item()/n
                heapq.heappush(queue,(costs[i]+partial,i,j))
        else:
            w,d2,rest=cache[i]
            cost=bound+losses(candidate(w,d2,j),rest).sum().item()/n
            if cost<best:
                best,winner=cost,i
    return winner,best,greedy


def execute(ds,method,seed,rate,split,steps,width,device):
    torch.manual_seed(seed)
    model=network(width).to(device)
    if method=='AdamW':
        opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=WD,foreach=False)
    elif method=='Nesterov':
        opt=torch.optim.SGD(model.parameters(),lr=rate,momentum=.9,nesterov=True)
    else:
        opt=JMProMoTorch(model,lr=rate,version=method if method[0].isdigit() else '4.1')
    def tensors(pair):
        return (torch.as_tensor(pair[0],device=device,dtype=torch.float32),
                torch.as_tensor(pair[1],device=device,dtype=torch.long))
    raw,probe=batches(ds[0],seed,steps)
    bs=[tensors(b) for b in raw]
    probes={i:tensors(b) for i,b in probe.items()}
    def lr(t):
        return .5*rate*(1+math.cos(math.pi*t/steps))
    count=changes=0
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for t in range(steps):
        x,y=bs[t]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x),y).backward()
        alpha=lr(t)
        if method in ('Inmediata','Astar','Enumerar') and t in probes and t+1<steps:
            i,_,greedy=plan(model,opt,bs[t+1],probes[t],alpha,lr(t+1),method)
            alpha*=MULT[i]
            count+=1
            changes+=int(i!=greedy)
        opt.param_groups[0]['lr']=alpha
        if method=='Nesterov':
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(1-alpha*WD)
        opt.step()
    if device=='cuda':
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else ''
    x,y=tensors(ds[split])
    with torch.no_grad():
        out=model(x)
        acc=(out.argmax(1)==y).double().mean().item()
        ce=F.cross_entropy(out,y).item()
    if not math.isfinite(ce):
        raise ValueError('Pérdida no finita')
    return dict(method=method,seed=seed,lr=rate,steps=steps,parameters=sum(p.numel() for p in model.parameters()),
                device=device,hardware=torch.cuda.get_device_name(0) if device=='cuda' else platform.machine(),
                torch_version=str(torch.__version__),acc=acc,ce=ce,seconds=elapsed,
                peak_MiB=peak,decisions=count,changes=changes)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    cli.add_argument('--out',type=Path,default=Path('replica/torch.csv'))
    cli.add_argument('--width',type=int,default=256)
    cli.add_argument('--steps',type=int,default=120)
    cli.add_argument('--folds',type=int,choices=range(1,6),default=1)
    cli.add_argument('--seeds',type=int,default=3)
    cli.add_argument('--tune',type=int,default=1)
    cli.add_argument('--enumerate',action='store_true')
    args=cli.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        cli.error('CUDA no disponible. Revisa el controlador y la instalación de PyTorch con CUDA.')
    if min(args.steps,args.seeds,args.tune,args.width)<1 or args.width<2 or args.tune>80:
        cli.error('Configuración inválida')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    methods=METHODS+(('Enumerar',) if args.enumerate else ())
    rows=[]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for fold in range(args.folds):
        ds,_=data('Digits-MLP',fold)
        best={}
        def trial(method,rate,split,seed,steps):
            return execute(ds,method,seed,rate,split,steps,args.width,args.device)
        for m in methods:
            rates=(.001,.003,.01) if m=='AdamW' else (.03,.1,.3)
            trial(m,rates[0],1,400,4)
            scores=[]
            for rate in rates:
                trials=[trial(m,rate,1,410+j,args.steps) for j in range(args.tune)]
                rows.extend(dict(fold=fold,phase='val',**r) for r in trials)
                scores.append(np.mean([r['ce'] for r in trials]))
            best[m]=rates[int(np.argmin(scores))]
        for seed in range(510,510+args.seeds):
            for m in np.random.default_rng(seed+fold).permutation(methods).tolist():
                row=trial(m,best[m],2,seed,args.steps)
                rows.append(dict(fold=fold,phase='test',**row))
        save(args.out,rows)
        print('Pliegue',fold,'tasas',best,flush=True)
    for m in methods:
        group=[r for r in rows if r['phase']=='test' and r['method']==m]
        print(m,'exactitud %, CE, segundos',*[round(np.mean([r[k] for r in group])*mult,5)
                for k,mult in (('acc',100),('ce',1),('seconds',1))])


if __name__=='__main__':
    main()

