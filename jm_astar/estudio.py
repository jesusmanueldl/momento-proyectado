"""Comparación predefinida. Ejecutar desde la raíz con python -m jm_astar.estudio."""
from experimento import (np, argparse, Path, math, ProcessPoolExecutor, net, data,
                         ADAM, OTHER, N, WD, batches, direccion, thread_time)
import csv
import gzip
from .plan import buscar, candidatos

METODOS = ("AdamW", "Inmediata", "JM-ProMo A*")
TAREAS = ("Digits-CNN", "Digits-MLP")


def dir_global(g, v):
    return direccion(g, v, (slice(None),))


def simular(ds, metodo, seed, rate, split, reloj=False, auditor=None):
    cnn = ds[0][0].ndim == 3
    fn = net.conv if cnn else net.forward
    p, v, m = net.init(seed) if cnn else net.initial(64, 10, seed)[:3]
    bs, probes = batches(ds[0], seed, 4000 if reloj else N)
    t = ramas = rutas = decisiones = cambios = segundos = 0
    def lr(frac):
        return rate*.5*(1+math.cos(math.pi*frac))
    start = thread_time()
    while t < len(bs):
        if reloj:
            used = (thread_time()-start)/.16
            if t and used >= 1 and t%20 != 1:
                break
            if t%20 != 1:
                frac = min(1.,used)
        else:
            frac = t/N
        eta = lr(frac)
        g = fn(p,bs[t],True)
        if metodo == 'AdamW':
            m = .9*m + .1*g
            v = .999*v + .001*g*g
            d = (m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
        elif t in probes:
            probe = probes[t]
            def loss(w):
                return float(np.mean(fn(w,probe)[0]))
            if metodo == 'Inmediata':
                first,v = candidatos(p,v,g,dir_global,loss,eta,WD)
                p = min(first,key=lambda a:a[:2])[2]
                t += 1
            else:
                b2 = bs[t+1]
                args = (p,v,g,dir_global,lambda w:fn(w,b2,True),loss,eta,
                        eta if reloj else lr((t+1)/N),WD)
                decision = buscar(*args)
                if auditor is not None:
                    auditor(t,args,decision)
                p,v = decision.pesos,decision.momento
                ramas += decision.ramas
                rutas += decision.rutas
                cambios += int(decision.i!=decision.inicial)
                segundos += int(decision.j!=0)
                t += 2
            decisiones += 1
            continue
        else:
            d,v = dir_global(g,v)
        p = (1-eta*WD)*p-eta*d
        t += 1
    else:
        if reloj:
            raise RuntimeError('Se agotaron los lotes antes del presupuesto')
    elapsed = thread_time()-start
    ce,pred = fn(p,ds[split])
    return dict(method=metodo,seed=seed,lr=rate,steps=t,cpu_ms=elapsed*1000,
                acc=float(np.mean(pred==ds[split][1])),ce=float(np.mean(ce)),
                decisions=decisiones,expanded=ramas,complete=rutas,
                changed_first=cambios,changed_second=segundos)


def job(args):
    task,fold,reloj = args
    ds,_ = data(task,fold)
    rows = []
    chosen = {}
    def trial(m,s,r,split):
        res = simular(ds,m,s,r,split,reloj)
        rows.append(dict(task=task,fold=fold,phase='val' if split==1 else 'test',**res))
        return res['ce']
    for m in METODOS:
        grid = ADAM if m=='AdamW' else OTHER
        losses = [np.mean([trial(m,s,r,1) for s in (810,811)]) for r in grid]
        chosen[m] = grid[int(np.argmin(losses))]
    for seed in range(820,825):
        for m in np.random.default_rng(seed+fold).permutation(METODOS).tolist():
            trial(m,seed,chosen[m],2)
    print(task,fold,reloj,chosen,flush=True)
    return rows


def guardar(path, rows):
    with gzip.open(path,'wt',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/astar'))
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--mode',choices=('all','steps','cpu'),default='all')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for budget in (('steps','cpu') if args.mode=='all' else [args.mode]):
        tasks = TAREAS if budget=='steps' else TAREAS[:1]
        jobs = [(t,f,budget=='cpu') for t in tasks for f in range(5)]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results=[r for group in pool.map(job,jobs) for r in group]
        guardar(args.out/(budget+'.csv.gz'),results)
