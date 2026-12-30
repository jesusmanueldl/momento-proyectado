"""Desde la raíz, ejecutar python -m v5.estudio --out replica/v5."""
from experimento import (np, net, math, argparse, Path, ProcessPoolExecutor, N, WD, MULT,
    ADAM, OTHER, TASKS, data, batches, loss, direccion, MomentoProyectado, thread_time,
    astar, StratifiedKFold, train_test_split, StandardScaler, save)
from sklearn.metrics import f1_score
from sklearn.datasets import make_moons
from jm_promo import JMProMo

TAREAS = TASKS + ('Ruido-MLP', 'Lunas-MLP')
METODOS = ('AdamW', 'Nesterov', 'V4.1', 'V4.4', 'Escala', 'V5.0', 'Alterno', 'V5.1')
CONTROL = ('V4.4','Escala','V5.0','Alterno','V5.1')


def datos(task, fold):
    if task == 'Ruido-MLP':
        ds, indices = data('Digits-MLP', fold)
        y = ds[0][1]
        rng = np.random.default_rng(96010 + fold)
        ix = rng.choice(len(y), round(.2*len(y)), replace=False)
        y[ix] = (y[ix] + rng.integers(1, 10, len(ix))) % 10
        return ds, indices
    if task != 'Lunas-MLP':
        return data(task, fold)
    x,y = make_moons(2400, noise=.25, random_state=96002)
    x = np.c_[x, np.random.default_rng(96003).normal(size=(len(y),14))]
    rest, test = list(StratifiedKFold(5,shuffle=True,random_state=90502).split(x,y))[fold]
    train,val = train_test_split(rest,test_size=.25,stratify=y[rest],random_state=90503+fold)
    x = StandardScaler().fit(x[train]).transform(x)
    return tuple((x[i],y[i]) for i in (train,val,test)), (train,val,test)


def run(ds, method, seed, rate, split, timed=False, steps=N):
    x,y = ds[0]
    cnn = x.ndim==3
    fn = net.conv if cnn else net.forward
    p,m,v = net.init(seed) if cnn else net.initial(x.shape[1],int(y.max())+1,seed)[:3]
    cut = net.L if cnn else (x.shape[1]+1)*net.H
    opt = MomentoProyectado((cut,) if method=='V4.4' else ())
    if method in JMProMo.modos:
        opt = JMProMo((cut,), modo=method)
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
        elif method=='Inmediata' and t in probes:
            d,m = direccion(g,m,(slice(None),))
            candidates = [p-a*lr*(d+WD*p) for a in MULT]
            p = min(candidates,key=lambda w:loss(w,probes[t],cnn).mean())
            decisions += 1
        elif method=='Astar' and t in probes:
            frac2 = frac if timed else min(1.,(t+1)/steps)
            lr2 = .5*rate*(1+math.cos(math.pi*frac2))
            p,m,_,selected,greedy = astar(p,m,g,bs[t+1],probes[t],lr,lr2,cnn)
            decisions += 1
            changes += int(selected!=greedy)
        elif method in ('Astar','Inmediata'):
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
                ce=float(np.mean(z)),f1=f1_score(truth,pred,average='macro'),decisions=decisions,changes=changes,
                opportunities=getattr(opt,'oportunidades',0), local=getattr(opt,'locales',0),
                observations=getattr(opt,'observaciones',0), score=getattr(opt,'score',0.))



def pliegue(args):
    task,fold,timed = args
    ds,_ = datos(task,fold)
    methods = METODOS + (('Inmediata','Astar') if task=='Digits-CNN' else ())
    rows = []
    best = {}
    def execute(method,seed,lr,phase):
        values = run(ds,method,seed,lr,1 if phase=='val' else 2,timed)
        rows.append(dict(task=task,fold=fold,phase=phase,**values))
        return values['ce']
    for method in methods:
        rates = ADAM if method=='AdamW' else OTHER
        costs = [np.mean([execute(method,s,lr,'val') for s in (50,51)]) for lr in rates]
        best[method] = rates[int(np.argmin(costs))]
    for seed in range(210,215):
        for method in np.random.default_rng(fold+seed).permutation(methods).tolist():
            execute(method,seed,best[method],'test')
        if not timed:
            for method in CONTROL:
                execute(method,seed,best['V4.1'],'common')
    print(task,fold,best,flush=True)
    return rows


def main():
    import gzip, csv
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/v5'))
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--mode',choices=('steps','cpu','all'),default='all')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for mode in (('steps','cpu') if args.mode=='all' else (args.mode,)):
        tasks = TAREAS if mode=='steps' else ('Digits-CNN',)
        jobs = [(t,f,mode=='cpu') for t in tasks for f in range(5)]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows=[r for part in pool.map(pliegue,jobs) for r in part]
        with gzip.open(args.out/(mode+'.csv.gz'),'wt',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
