"""Referencia densa de JM-ProMo 4.1, 5.0 y 5.1 para PyTorch en un dispositivo."""
import math
import torch
from torch import nn


def _ratio(num, den):
    return num / torch.where(den>0, den, torch.ones_like(den))


def directions(g,v,sizes,mu,global_only=False):
    v1=mu*v+g
    base=g+mu*v1
    c=_ratio(torch.dot(v,g),torch.dot(g,g)).clamp_max(0)
    a=base-(mu**2*c)*g
    if global_only:
        return a,v1
    local=[]
    for gb,vb,db in zip(g.split(sizes),v.split(sizes),base.split(sizes)):
        cb=_ratio(torch.dot(vb,gb),torch.dot(gb,gb)).clamp_max(0)
        local.append(db-(mu**2*cb)*gb)
    local=torch.cat(local)
    return a,local*_ratio(a.norm(),local.norm()),v1


def blocks(model):
    groups=[]
    for layer in model.modules():
        ps=[p for p in layer.parameters(recurse=False) if p.requires_grad]
        if ps:
            groups.append(ps)
    return groups


class JMProMoTorch(torch.optim.Optimizer):
    """Cada bloque agrupa los parámetros directos de un módulo.

    Se admiten gradientes densos, un dispositivo y una tasa para toda la red.
    """
    def __init__(self,model,lr=0.1,version='5.1',mu=.9,wd=.01,rho=.9):
        groups=blocks(model)
        params=[p for group in groups for p in group]
        if (not params or len({id(p) for p in params})!=len(params) or
            len({(p.dtype,p.device) for p in params})!=1 or
            params[0].dtype not in (torch.float32,torch.float64)):
            raise ValueError('Usar pesos sin compartir, del mismo tipo FP32/64 y dispositivo')
        if not (0<=mu<1 and 0<=rho<1 and wd>=0 and lr>=0 and
                math.isfinite(lr) and math.isfinite(wd) and version in ('4.1','5.0','5.1')):
            raise ValueError('Hiperparámetros inválidos')
        self.sizes=[sum(p.numel() for p in group) for group in groups]
        super().__init__(params,dict(lr=lr,version=version,mu=mu,wd=wd,rho=rho))

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        if len(self.param_groups)!=1:
            raise ValueError('Se admite un solo grupo de parámetros')
        h=self.param_groups[0]
        ps=h['params']
        if any(p.grad is None or p.grad.layout!=torch.strided for p in ps):
            raise ValueError('Cada parámetro entrenable debe recibir gradiente denso')
        g=nn.utils.parameters_to_vector([p.grad.contiguous() for p in ps])
        state=self.state[ps[0]]
        if 'v' not in state:
            state['v']=torch.zeros_like(g)
        if h['version']=='4.1':
            d,state['v']=directions(g,state['v'],self.sizes,h['mu'],True)
        else:
            a,b,state['v']=directions(g,state['v'],self.sizes,h['mu'])
            d=b
            if h['version']=='5.1':
                if 'score' not in state:
                    state['score']=g.new_zeros(())
                    state['prev']=torch.zeros_like(g)
                    state['valid']=g.new_zeros(())
                norm=g.norm()
                score=state['score']
                z=_ratio(g@state['prev'],norm)
                valid=(state['valid']>0)&(norm>0)
                score=torch.where(valid,score+(1-h['rho'])*(z-score),score)
                delta=b-a
                size=delta.norm()
                opportunity=size>32*torch.finfo(g.dtype).eps*a.norm()
                d=torch.where(opportunity & (score>0),b,a)
                state.update(prev=_ratio(delta,size),score=score,
                             valid=(opportunity & (h['lr']>0)).to(g.dtype))
        for p,di in zip(ps,d.split([p.numel() for p in ps])):
            p.mul_(1-h['lr']*h['wd']).add_(di.view_as(p),alpha=-h['lr'])
        return loss

