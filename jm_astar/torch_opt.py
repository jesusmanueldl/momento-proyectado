"""Una interfaz para JM-ProMo A* en redes densas o convolucionales deterministas."""
import math
import torch
from torch import nn
from torch.func import functional_call
from .plan import buscar


class JMProMoAStar(torch.optim.Optimizer):
    """step() consume un gradiente. step_pair() consume dos lotes y una sonda.

    Para clasificar en un solo dispositivo con parámetros densos y sin estado mutable.
    La aplicación controla el calendario y proporciona el gradiente del primer lote.
    """
    def __init__(self, model, lr=0.1, momentum=0.9, weight_decay=0.01):
        named = list(model.named_parameters(remove_duplicate=False))
        params = [p for _,p in named]
        if (not params or len(set(map(id,params))) != len(params) or
                len({(p.device,p.dtype) for p in params}) != 1 or
                not all(p.requires_grad and p.is_contiguous() for p in params) or
                params[0].dtype not in (torch.float32,torch.float64)):
            raise ValueError("Usar pesos entrenables, contiguos, sin compartir y de un solo tipo FP32/64")
        if (any(True for _ in model.buffers()) or
                any(isinstance(m,nn.modules.dropout._DropoutNd) for m in model.modules())):
            raise ValueError("Se requiere un modelo determinista sin buffers ni dropout")
        if not (0<=momentum<1 and 0<=lr and math.isfinite(lr)
                and 0<=weight_decay and math.isfinite(weight_decay)):
            raise ValueError("Hiperparámetros inválidos")
        self.model=model
        self.names=[name for name,_ in named]
        self.sizes=[p.numel() for p in params]
        super().__init__(params,dict(lr=lr,momentum=momentum,weight_decay=weight_decay))

    def _inputs(self):
        if len(self.param_groups)!=1:
            raise ValueError("Se admite un solo grupo")
        h=self.param_groups[0]
        if not math.isfinite(h['lr']) or h['lr']<0:
            raise ValueError("Tasa inválida")
        ps=h['params']
        if any(p.grad is None or p.grad.layout!=torch.strided for p in ps):
            raise ValueError("Falta un gradiente denso del primer lote")
        g=torch.cat([p.grad.reshape(-1) for p in ps])
        state=self.state[ps[0]]
        if 'velocity' not in state:
            state['velocity']=torch.zeros_like(g)
        return h,ps,g,state

    def _direction(self, g, v):
        mu=self.param_groups[0]['momentum']
        gg=g@g
        c=((v@g)/torch.where(gg>0,gg,torch.ones_like(gg))).clamp_max(0)
        v1=mu*v+g
        return g+mu*v1-(mu**2*c)*g,v1

    @torch.no_grad()
    def step(self,closure=None):
        value=None
        if closure is not None:
            with torch.enable_grad():
                value=closure()
        h,ps,g,state=self._inputs()
        d,state['velocity']=self._direction(g,state['velocity'])
        for p,di in zip(ps,d.split(self.sizes)):
            p.mul_(1-h['lr']*h['weight_decay']).add_(di.view_as(p),alpha=-h['lr'])
        return value

    @torch.no_grad()
    def step_pair(self, second_batch, probe, next_lr, loss_fn=nn.functional.cross_entropy):
        """Aplicar dos pasos completos. No volver a entrenar con second_batch."""
        h,ps,g,state=self._inputs()
        p=nn.utils.parameters_to_vector(ps)
        def loss(w,batch):
            weights={k:t.view_as(param) for k,param,t in zip(self.names,ps,w.split(self.sizes))}
            pred=functional_call(self.model,weights,(batch[0],),strict=True)
            return loss_fn(pred,batch[1])
        def grad2(w):
            with torch.enable_grad():
                z=w.detach().requires_grad_()
                return torch.autograd.grad(loss(z,second_batch),z)[0]
        pick=buscar(p,state['velocity'],g,self._direction,grad2,
                    lambda w:loss(w,probe).item(),h['lr'],next_lr,h['weight_decay'])
        for param,val in zip(ps,pick.pesos.split(self.sizes)):
            param.copy_(val.view_as(param))
        state['velocity']=pick.momento
        return dict(first=pick.i,second=pick.j,expanded=pick.ramas,
                    completed=pick.rutas,cost=pick.coste)
