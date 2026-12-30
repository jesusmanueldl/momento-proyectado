"""Red densa y CNN pequeña, con gradientes explícitos en doble precisión."""
import numpy as np

H = 64
F = 8
L = 10 * F

def initial(d,c,seed):
    rng=np.random.default_rng(seed)
    def mat(n,m):
        return np.vstack([rng.normal(size=(n,m))*np.sqrt(2/(n+m)),np.zeros((1,m))]).ravel()
    p=np.r_[mat(d,H),mat(H,c)]
    return p, np.zeros_like(p),np.zeros_like(p),0
def forward(p,xy,grad=False,individual=False):
    x,y=xy
    l=(x.shape[1]+1)*H
    w=p[:l].reshape(-1,H)
    u=p[l:].reshape(H+1,-1)
    a=np.tanh(x@w[:-1]+w[-1])
    z=a@u[:-1]+u[-1]
    z-=z.max(axis=1,keepdims=True)
    e=np.exp(z)
    den=e.sum(axis=1,keepdims=True)
    rows=np.arange(len(y))
    if grad:
        dz=e/den
        dz[rows,y]-=1
        dz/=len(y)
        da=(dz@u[:-1].T)*(1-a*a)
        return np.concatenate(((x.T@da).ravel(), da.sum(0),(a.T@dz).ravel(),dz.sum(0)))
    loss=np.log(den[:,0])-z[rows,y]
    if individual: return loss
    return loss.mean(),z.argmax(1)

def init(seed):
    r=np.random.default_rng(seed)
    p=np.r_[r.normal(0,np.sqrt(2/9),9*F),np.zeros(F),r.normal(0,np.sqrt(2/(9*F+10)),9*F*10),np.zeros(10)]
    return p,np.zeros_like(p),np.zeros_like(p)
def conv(p,b,grad=False):
    x,y=b;n=len(y)
    k=p[:9*F].reshape(9,F); bias=p[9*F:L]
    w=p[L:-10].reshape(9*F,10)
    xx=x.reshape(-1,9)
    z=xx@k+bias
    h=np.maximum(0,z).reshape(n,3,2,3,2,F).mean(axis=(2,4)).reshape(n,-1)
    logits=h@w+p[-10:]
    logits-=logits.max(axis=1,keepdims=True)
    e=np.exp(logits);den=e.sum(1)
    idx=np.arange(n)
    if not grad:return np.log(den)-logits[idx,y],logits.argmax(1)
    dy=e/den[:,None]
    dy[idx,y]-=1
    dy/=n
    dh=(dy@w.T).reshape(n,3,1,3,1,F)
    dz=np.broadcast_to(dh,(n,3,2,3,2,F)).reshape(-1,F)*.25*(z>0)
    return np.concatenate(((xx.T@dz).ravel(),dz.sum(0),(h.T@dy).ravel(),dy.sum(0)))
