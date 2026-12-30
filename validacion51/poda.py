"""Ejecutar desde la raíz con python -m validacion51.poda."""
import experimento as e
import csv
import gzip
import statistics
from pathlib import Path
from time import thread_time_ns
from unittest.mock import patch
import argparse
import numpy as np

def completa(p,v,g,b2,probe,lr,lr2,cnn):
    d,v1=e.direccion(g,v,(slice(None),))
    first=[p-lr*a*(d+e.WD*p) for a in e.MULT]
    best=float('inf')
    for i,w in enumerate(first):
        c=e.loss(w,probe,cnn).mean()
        grad=e.net.conv(w,b2,True)
        d2,_=e.direccion(grad,v1,(slice(None),))
        for m in e.MULT:
            z=w-lr2*m*(d2+e.WD*w)
            cost=c+e.loss(z,probe,cnn).mean()
            if cost<best:
                best,winner=cost,i
    return best,winner


def comparar(args,rng):
    # Contar llamadas fuera de las mediciones.
    sizes=[]
    original=e.loss
    def count(w,b,cnn):
        sizes.append(len(b[1]))
        return original(w,b,cnn)
    with patch.object(e,'loss',count):
        w,v,minimum,index,greedy=e.astar(*args)
    exhaustive,which=completa(*args)
    assert abs(minimum-exhaustive)<1.e-9 and index==which
    ns=[[],[]]
    for _ in range(3):
        for j in rng.permutation(2):
            fn=(e.astar,completa)[j]
            start=thread_time_ns()
            fn(*args)
            ns[j].append(thread_time_ns()-start)
    # Una expansión de primer nivel hace tres evaluaciones parciales.
    # Contamos las extracciones del nivel uno directamente desde la cola.
    pops=[]
    heappop=e.heapq.heappop
    def pop(queue):
        obj=heappop(queue)
        pops.append(obj)
        return obj
    with patch.object(e.heapq,'heappop',pop):
        e.astar(*args)
    expanded=sum(j<0 and bound<=minimum+1.e-14 for bound,i,j in pops)
    full=len(sizes)-3-3*expanded
    assert 1<=full<=3*expanded<=9
    return w,v,dict(first=expanded,full=full,probe_examples=sum(sizes),
                    calls=len(sizes),changed=int(index!=greedy),err=abs(minimum-exhaustive),
                    astar_us=statistics.median(ns[0])/1000,enum_us=statistics.median(ns[1])/1000)


def run():
    rows=[]
    rng=np.random.default_rng(712)
    for series,path in [('4.4','resultados/prueba_steps.csv'),('5.1','v5/datos/steps.csv.gz')]:
        with (gzip.open if path.endswith('.gz') else open)(path,'rt',encoding='utf8') as f:
            for r in csv.DictReader(f):
                if r.get('phase','test')!='test' or r['method']!='Astar' or r['task']!='Digits-CNN':
                    continue
                fold,seed,rate=int(r['fold']),int(r['seed']),float(r['lr'])
                ds,_=e.data('Digits-CNN',fold)
                bs,probes=e.batches(ds[0],seed,e.N)
                p,v,_=e.net.init(seed)
                def lr(t):
                    return .5*rate*(1+e.math.cos(e.math.pi*t/e.N))
                for t,b in enumerate(bs):
                    g=e.net.conv(p,b,True)
                    if t in probes:
                        p,v,info=comparar((p,v,g,bs[t+1],probes[t],lr(t),lr(t+1),True),rng)
                        rows.append(dict(series=series,fold=fold,seed=seed,step=t,**info))
                    else:
                        d,v=e.direccion(g,v,(slice(None),))
                        p=(1-lr(t)*e.WD)*p-lr(t)*d
                assert abs(e.net.conv(p,ds[2])[0].mean()-float(r['ce']))<1.e-9
    assert len(rows)==600
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=Path('replica/poda.csv.gz'))
    out=cli.parse_args().out
    rows=run()
    out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(out,'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for name in ('4.4','5.1','ambas'):
        group=[r for r in rows if name=='ambas' or r['series']==name]
        print(name,len(group),{k:sum(r[k] for r in group) for k in ['first','full','probe_examples','calls','changed']})
        print('Medianas CPU en μs', [statistics.median(r[k] for r in group) for k in ['astar_us','enum_us']])
        print('Mediana del cociente',statistics.median(r['astar_us']/r['enum_us'] for r in group))
        print('Error máximo',max(r['err'] for r in group))

