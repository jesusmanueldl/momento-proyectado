"""Reproduce V4.1 y compara dos intervenciones desde el mismo estado y tasa."""
from experimento import (data, batches, net, np, math, Path, argparse, ProcessPoolExecutor,
                         direccion, N, WD, save, loss, run)
import csv


def audit(job):
    task, fold, seed, rate = job
    ds,_ = data(task,fold)
    x,y = ds[0]
    cnn = x.ndim==3
    fn = net.conv if cnn else net.forward
    p,v,_ = net.init(seed) if cnn else net.initial(x.shape[1],int(y.max())+1,seed)[:3]
    cut = net.L if cnn else (x.shape[1]+1)*net.H
    blocks = (slice(None,cut),slice(cut,None))
    bs,probes = batches(ds[0],seed,N)
    count = masked = ascent = 0
    probes_out = []
    worst = 0.
    for t,b in enumerate(bs):
        g = fn(p,b,True)
        signs = np.array([g[k]@v[k] for k in blocks])
        mixed = bool(signs.min()<0<signs.max())
        hidden = mixed and g@v>=0
        count += mixed
        masked += int(hidden)
        a,mem = direccion(g,v,(slice(None),))
        d,_ = direccion(g,v,blocks)
        boost = float(g@(d-a))
        target = .81*min(np.maximum(signs,0).sum(),np.maximum(-signs,0).sum())
        worst = max(worst,abs(target-boost))
        assert np.isclose(boost,target,rtol=1e-9,atol=1e-11)
        ascent += int(any(g[k]@a[k]<-1.e-12 for k in blocks))
        lr = rate*.5*(1+math.cos(math.pi*t/N))
        baseline = (1-lr*WD)*p-lr*a
        if t%20 in (0,1):
            alternative = (1-lr*WD)*p-lr*d
            probe = probes[t-t%20]
            def delta(batch):
                return float(loss(alternative,batch,cnn).mean()-loss(baseline,batch,cnn).mean())
            probes_out.append(dict(task=task,fold=fold,seed=seed,step=t,opposite=int(mixed),
                              hidden=int(hidden),boost=boost,delta_batch=delta(b),delta_probe=delta(probe)))
        p,v = baseline,mem
    alt = run(ds,'V4.4',seed,rate,2)
    return dict(task=task,fold=fold,seed=seed,lr=rate,steps=N,opposite=count,hidden=masked,
                ascent=ascent,error=worst,acc44=alt['acc'],ce44=alt['ce'],
                acc41=(fn(p,ds[2])[1]==ds[2][1]).mean(),ce41=loss(p,ds[2],cnn).mean()),probes_out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--out',type=Path,default=Path('replica'))
    args=parser.parse_args()
    with (args.out/'prueba_steps.csv').open(encoding='utf8') as f:
        jobs=[(r['task'],int(r['fold']),int(r['seed']),float(r['lr']))
              for r in csv.DictReader(f) if r['method']=='V4.1']
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result=list(pool.map(audit,jobs))
    save(args.out/'mecanismo.csv',[r for r,_ in result])
    save(args.out/'sondas.csv',[r for _,rows in result for r in rows])
