"""Estudio por pliegues. Ejecutar con Python 3.12 en CPU."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import heapq
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import thread_time
import numpy as np
from sklearn.datasets import load_digits, load_breast_cancer, load_wine, make_classification
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import modelos as net
from optimizador import direccion, MomentoProyectado

TASKS = ('Digits-MLP', 'Wine-MLP', 'WDBC-MLP', 'Sintetico-MLP', 'Digits-CNN')
METHODS = ('AdamW', 'Nesterov', 'V4.1', 'V4.4', 'Astar')
ADAM = (.0003, .001, .003, .01, .03, .1, .2)
OTHER = (.003, .01, .03, .1, .3, .6, 1.)
N, B, P, WD = 240, 64, 24, .01
MULT = (.5, 1., 2.)


def data(task, fold):
    if task.startswith('Digits'):
        x, y = load_digits(return_X_y=True)
    elif task == 'Wine-MLP':
        x, y = load_wine(return_X_y=True)
    elif task == 'WDBC-MLP':
        x, y = load_breast_cancer(return_X_y=True)
    else:
        x, y = make_classification(n_samples=3000, n_features=32, n_informative=16,
                n_redundant=8, n_classes=5, n_clusters_per_class=2, class_sep=1.3,
                flip_y=.05, random_state=90501)
    splits = StratifiedKFold(5, shuffle=True, random_state=90502)
    rest, test = list(splits.split(x,y))[fold]
    train, val = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=90503+fold)
    if task.endswith('CNN'):
        x = (x.reshape(-1,8,8)-8.)/8.
        x = np.lib.stride_tricks.sliding_window_view(x,(3,3),axis=(1,2)).reshape(len(y),36,9).copy()
    else:
        x = StandardScaler().fit(x[train]).transform(x)
    return tuple((x[i],y[i]) for i in (train,val,test)), (train,val,test)


def batches(train, seed, n):
    x,y = train
    rng = np.random.default_rng(seed+91000)
    result, probes = [], {}
    for t in range(0,n,20):
        order = rng.permutation(len(y))
        p = order[:P]
        probes[t] = x[p],y[p]
        first = rng.choice(order[P:],size=(2,B))
        other = rng.integers(len(y),size=(18,B))
        result.extend((x[i],y[i]) for i in np.vstack([first,other]))
    return result, probes


def loss(p,b,cnn):
    if cnn:
        return net.conv(p,b)[0]
    return net.forward(p,b,individual=True)


def astar(p,v,g,b2,probe,lr,lr2,cnn):
    """A* local. Arcos de evaluación parcial antes de completar la segunda pérdida."""
    grad_fn = net.conv if cnn else net.forward
    d,v1 = direccion(g,v,(slice(None),))
    first = [p-lr*a*(d+WD*p) for a in MULT]
    values = [loss(w,probe,cnn) for w in first]
    l1 = [z.mean() for z in values]
    frontier = [(cost,i,-1) for i,cost in enumerate(l1)]
    heapq.heapify(frontier)
    cache = {}
    best, winner = math.inf, 0
    while frontier:
        lower,i,j = heapq.heappop(frontier)
        if lower > best+1e-14:
            break
        if j < 0:
            grad = grad_fn(first[i],b2,True)
            d2,_ = direccion(grad,v1,(slice(None),))
            ix = np.argsort(-values[i],kind='stable')
            top = tuple(a[ix[:P//2]] for a in probe)
            rest = tuple(a[ix[P//2:]] for a in probe)
            for j2,mult in enumerate(MULT):
                w = first[i]-lr2*mult*(d2+WD*first[i])
                cache[i,j2] = w,rest
                bound = l1[i]+loss(w,top,cnn).sum()/P
                heapq.heappush(frontier,(bound,i,j2))
        else:
            w,rest = cache[i,j]
            val = lower+loss(w,rest,cnn).sum()/P
            if val < best:
                best, winner = val,i
    return first[winner],v1,best,winner,int(np.argmin(l1))


def run(ds, method, seed, rate, split, timed=False, steps=N):
    x,y = ds[0]
    cnn = x.ndim==3
    fn = net.conv if cnn else net.forward
    p,m,v = net.init(seed) if cnn else net.initial(x.shape[1],int(y.max())+1,seed)[:3]
    cut = net.L if cnn else (x.shape[1]+1)*net.H
    opt = MomentoProyectado((cut,) if method=='V4.4' else ())
    bs,probes = batches(ds[0],seed,steps if not timed else 6000)
    changes = decisions = 0
    tic = thread_time()
    for t,b in enumerate(bs):
        if timed:
            frac = (thread_time()-tic)/.16
            if t and frac >= 1:
                break
        else:
            if t >= steps:
                break
            frac = t/steps
        lr = .5*rate*(1+math.cos(math.pi*min(1.,frac)))
        g = fn(p,b,True)
        if method == 'AdamW':
            m = .9*m+.1*g
            v = .999*v+.001*g*g
            d = (m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
            p = (1-lr*WD)*p-lr*d
        elif method == 'Nesterov':
            m = .9*m+g
            p = (1-lr*WD)*p-lr*(g+.9*m)
        elif method=='Astar' and t in probes:
            frac2 = frac if timed else min(1.,(t+1)/steps)
            lr2 = .5*rate*(1+math.cos(math.pi*frac2))
            p,m,_,selected,greedy = astar(p,m,g,bs[t+1],probes[t],lr,lr2,cnn)
            decisions += 1
            changes += int(selected!=greedy)
        elif method=='Astar':
            d,m = direccion(g,m,(slice(None),))
            p = (1-lr*WD)*p-lr*d
        else:
            p = opt.step(p,g,lr)
    else:
        if timed:
            raise RuntimeError('Insuficientes lotes para el presupuesto de CPU')
        t = steps
    elapsed = thread_time()-tic
    z,pred = fn(p,ds[split])
    truth = ds[split][1]
    return dict(method=method,seed=seed,lr=rate,steps=t,cpu_s=elapsed,acc=float((pred==truth).mean()),
                ce=float(np.mean(z)),f1=f1_score(truth,pred,average='macro'),decisions=decisions,changes=changes)


def trial(args):
    task,fold,timed = args
    ds,_ = data(task,fold)
    tune,test,chosen = [],[],{}
    meta = dict(task=task,fold=fold,budget='cpu' if timed else 'steps')
    for method in METHODS:
        rates = ADAM if method=='AdamW' else OTHER
        scores = []
        for lr in rates:
            rows = [dict(**meta,**run(ds,method,seed,lr,1,timed)) for seed in (30,31)]
            scores.append(np.mean([r['ce'] for r in rows]))
            tune.extend(rows)
        chosen[method] = rates[int(np.argmin(scores))]
    for seed in range(110,115):
        for method in np.random.default_rng(fold+seed).permutation(METHODS).tolist():
            test.append(dict(**meta,**run(ds,method,seed,chosen[method],2,timed)))
    print(meta,chosen,flush=True)
    return tune,test


def save(file,rows):
    with open(file,'w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--out',type=Path,default=Path('replica'))
    cli.add_argument('--mode',choices=['steps','cpu','all'],default='all')
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for mode in (['steps','cpu'] if args.mode=='all' else [args.mode]):
        tasks = TASKS if mode=='steps' else ['Digits-CNN']
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            pieces = list(pool.map(trial,[(t,f,mode=='cpu') for t in tasks for f in range(5)]))
        for j,key in enumerate(('ajuste','prueba')):
            save(args.out/f'{key}_{mode}.csv',[r for part in pieces for r in part[j]])
