"""Árboles en estados históricos. No se realimentan los futuros simulados."""
from ..estudio import (np, N, WD, net, data, simular, dir_global, guardar, math,
                       argparse, Path, ProcessPoolExecutor)
from ..activacion.ensayo import indices
from ..revision.controles import load
from .arbol import buscar, minimos
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("replica/teoria")
A = (1., .5, 2., .25, 4.)
CASES = [(3,h) for h in range(2,6)]+[(5,h) for h in range(2,5)]


def tree(args, batch_fn, extra, rate, t):
    """Tabla por prefijo. Las primeras dos transiciones son las históricas."""
    p, v, g0, direction, grad2, loss, lr, lr2, wd = args
    assert wd==WD
    rates = [lr, lr2]+[rate*.5*(1+math.cos(math.pi*((t+k)/N))) for k in range(2,5)]
    values = {}

    def visit(path,w,m):
        k = len(path)
        if k==5 or (k==4 and max(path)>=3):
            return
        if k==0:
            grad = g0
        elif k==1:
            grad = grad2(w)
        else:
            grad = batch_fn(w,extra[k-2],True)
        d, memory = direction(grad,m)
        for j in range(3 if k==4 else 5):
            eta = rates[k]*A[j]
            z = (1-eta*wd)*w-eta*d
            key = path+(j,)
            value = float(loss(z))
            if not math.isfinite(value) or value<0:
                raise ValueError((key,value))
            values[key] = value
            visit(key,z,memory)

    visit((),p,v)
    assert len(values)==5+25+125+625+243
    return values


def enumerate_all(values, m, h):
    """Oráculo independiente de la cola. Recalcula máximos desde cada hoja."""
    allowed = set(minimos(A[:m]))
    best = terminal = interior = reverse = inner_only = None
    local = {}
    for path in product(range(m),repeat=h):
        losses = [values[path[:i]] for i in range(1,h+1)]
        total = 0.
        for i in range(1,h+1):
            total += max(losses[:i])
        key = total,losses[0],path
        if best is None or key<best:
            best = key
        if path[-1] in allowed and (terminal is None or key<terminal):
            terminal = key
        # Diagnóstico posterior. Dejar el último paso totalmente libre.
        if all(j in allowed for j in path[1:-1]) and (inner_only is None or key<inner_only):
            inner_only = key
        old = local.get(path[:-1])
        if old is None or key<old:
            local[path[:-1]] = key
        if all(j in allowed for j in path[1:]) and (interior is None or key<interior):
            interior = key
        rev = total,losses[0],path[:-1],-path[-1]
        if reverse is None or rev<reverse:
            reverse = rev
    assert reverse[:3] == (best[0],best[1],best[2][:-1])
    return best,terminal,interior,-reverse[3],inner_only,sum(key[2][-1] not in allowed for key in local.values())


def inspect(values,m,h):
    primary, terminal, restricted, rev, inner, exceptions = enumerate_all(values,m,h)
    result = buscar(values.__getitem__,(m,)*h)
    path = result.ruta
    assert (result.coste,path)==(primary[0],primary[2])
    allowed = set(minimos(A[:m]))
    greedy = min(range(m),key=lambda j:values[(j,)])
    previous = max(values[path[:i]] for i in range(1,h))
    finals = [values[path[:-1]+(a,)] for a in range(m)]
    clipped = [max(previous,f) for f in finals]
    assert clipped[path[-1]]==min(clipped)
    # El último paso solo puede saltarse un mínimo anterior si falla esta
    # desigualdad de cuasiconvexidad en algún par de la malla (salvo redondeo).
    base = values[path[:-1]]
    violations = [(i,j) for i in range(m) for j in range(m) if A[i]<A[j]
                  and finals[i]>max(base,finals[j])]
    bad = int(path[-1] not in allowed)
    assert not bad or any(i<j and j==path[-1] for i,j in violations)
    assert terminal[0]>=primary[0] and restricted[0]>=terminal[0]
    assert restricted[0]>=inner[0]>=primary[0]
    assert (terminal[2]!=path)==bool(bad)
    return dict(m=m,h=h,route='.'.join(map(str,path)),cost=primary[0],
                greedy=greedy,change=int(path[0]!=greedy),
                expanded=result.expansiones,leaves=result.hojas,queries=result.consultas,
                terminal_nonrecord=bad,interior_nonrecord=int(any(i not in allowed for i in path[1:-1])),
                sampled_violation=int(bool(violations)),last_tie=int(rev!=path[-1]),
                last_alt=rev,terminal_gap=terminal[0]-primary[0],
                restricted_gap=restricted[0]-primary[0],
                restricted_changed=int(restricted[2]!=path),
                min_first=values[(greedy,)],safe=int(all(values[path[:i]]<=values[(greedy,)]
                    for i in range(1,h+1))),
                inner_only_gap=inner[0]-primary[0],local_exceptions=exceptions)


def extra_indices(n,excluded,fold,seed,t):
    candidates = np.setdiff1d(np.arange(n),excluded)
    rng = np.random.default_rng([17091,fold,seed,t])
    return rng.choice(candidates,size=(3,64),replace=True)


def job(row):
    task, fold, seed = row['task'],int(row['fold']),int(row['seed'])
    rate = float(row['lr'])
    ds,_ = data(task,fold)
    x,y = ds[0]
    _, probes,_ = indices(len(y),seed,N)
    fn = net.conv if task=='Digits-CNN' else net.forward
    records = []
    def check(t,args,selected):
        ix = extra_indices(len(y),probes[t],fold,seed,t)
        assert not np.intersect1d(ix,probes[t]).size
        values = tree(args,fn,[(x[r],y[r]) for r in ix],rate,t)
        for m,h in CASES:
            result = inspect(values,m,h)
            if m==3 and h==2:
                assert result['route']==f'{selected.i}.{selected.j}'
                assert result['cost']==selected.coste
                assert result['expanded']==selected.ramas+1 and result['leaves']==selected.rutas
            records.append(dict(task=task,fold=fold,seed=seed,step=t,**result))
    stats = simular(ds,'JM-ProMo A*',seed,rate,2,auditor=check)
    assert stats['acc']==float(row['acc']) and abs(stats['ce']-float(row['ce']))<1e-9
    print(task,fold,seed,len(records),flush=True)
    return records


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    jobs = [r for r in load(ROOT/'datos/steps.csv.gz') if
            r['phase']=='test' and r['method']=='JM-ProMo A*']
    assert len(jobs)==50
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for group in pool.map(job,jobs) for r in group]
    for m,h in CASES:
        selection = [r for r in rows if (r['m'],r['h'])==(m,h)]
        assert len(selection)==600
        guardar(args.out/f'm{m}_h{h}.csv.gz',selection)
