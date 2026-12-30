"""Control posterior para aislar el aporte de mirar un paso adicional con A*."""
from experimento import (np, net, csv, Path, argparse, ProcessPoolExecutor, data, batches,
                         save, N, MULT, astar, loss, direccion, math, WD)


def job(args):
    task,fold,seed,rate=args
    ds,_ = data(task,fold)
    x,y = ds[0]
    cnn=task.endswith('CNN')
    fn=net.conv if cnn else net.forward
    bs,probes=batches(ds[0],seed,N)
    rows=[]
    for strategy in ('Inmediata','Astar'):
        p,v,_=net.init(seed) if cnn else net.initial(x.shape[1],int(y.max())+1,seed)[:3]
        error=0.
        deviations=0
        for t,b in enumerate(bs):
            g=fn(p,b,True)
            d,m=direccion(g,v,(slice(None),))
            lr=rate*.5*(1+math.cos(math.pi*t/N))
            if t in probes:
                probe=probes[t]
                candidates=[p-a*lr*(d+WD*p) for a in MULT]
                costs=np.array([loss(w,probe,cnn).mean() for w in candidates])
                i=int(costs.argmin())
                if strategy=='Astar':
                    b2=bs[t+1]
                    lr2=rate*.5*(1+math.cos(math.pi*(t+1)/N))
                    _,_,value,i2,_=astar(p,v,g,b2,probe,lr,lr2,cnn)
                    gold=[]
                    for w,cost in zip(candidates,costs):
                        g2=fn(w,b2,True)
                        v2=.9*m+g2
                        dot=float(g2@g2)
                        cp=min(0.,float(m@g2)/dot) if dot else 0.
                        update=(1-.81*cp)*g2+.9*v2+WD*w
                        gold.append(cost+min(loss(w-lr2*a*update,probe,cnn).mean() for a in MULT))
                    error=max(error,abs(value-min(gold)),abs(gold[i2]-min(gold)))
                    assert error<1.e-9
                    deviations+=int(i!=i2)
                    i=i2
                p=candidates[i]
            else:
                p=(1-lr*WD)*p-lr*d
            v=m
        z,pred=fn(p,ds[2])
        rows.append(dict(task=task,fold=fold,seed=seed,lr=rate,method=strategy,
                         acc=(pred==ds[2][1]).mean(),ce=float(np.mean(z)),changes=deviations,
                         checks=len(probes) if strategy=='Astar' else 0,max_error=error))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--out',type=Path,default=Path('replica'))
    args=parser.parse_args()
    with (args.out/'prueba_steps.csv').open(encoding='utf8') as f:
        jobs=[(r['task'],int(r['fold']),int(r['seed']),float(r['lr']))
              for r in csv.DictReader(f) if r['method']=='Astar']
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=[r for part in pool.map(job,jobs) for r in part]
    save(args.out/'control_astar.csv',rows)
