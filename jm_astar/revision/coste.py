"""Auditoría de las nueve rutas y de la pérdida final en los estados históricos."""
from .controles import ROOT, OUT, load, Path, argparse, data, np, guardar
from ..estudio import simular
from ..plan import FACTORES, buscar


def tie(l1, losses):
    """Índices según el coste publicado y con la pérdida final como desempate."""
    costs = [l1+max(l1, l2) for l2 in losses]
    old = min(range(3), key=lambda j: (costs[j], j))
    alt = min(range(3), key=lambda j: (costs[j], losses[j], j))
    return old, alt, costs.count(costs[old])


def inspect(args, pick):
    p, v, g, direction, grad2, loss, lr, lr2, wd = args
    assert FACTORES == (1., .5, 2.)
    # Registrar las sondas realmente evaluadas por la búsqueda publicada.
    seen = []
    def record_gradient(w):
        seen.append([w, 0])
        return grad2(w)
    def record_loss(w):
        if seen:
            seen[-1][1] += 1
        return loss(w)
    replay = buscar(p, v, g, direction, record_gradient, record_loss, lr, lr2, wd)
    assert (replay.i, replay.j, replay.coste) == (pick.i, pick.j, pick.coste)
    assert len(seen)==pick.ramas and sum(n for _,n in seen)==pick.rutas
    d, v1 = direction(g,v)
    keys, l1s, l2s = [], [], []
    for i, a in enumerate(FACTORES):
        eta = lr*a
        w = (1-eta*wd)*p-eta*d
        l1 = float(loss(w))
        l1s.append(l1)
        if i==pick.i:
            evaluated = next(n for q,n in seen if np.array_equal(w,q))
        d2, v2 = direction(grad2(w), v1)
        row = []
        for j, b in enumerate(FACTORES):
            eta2 = lr2*b
            z = (1-eta2*wd)*w-eta2*d2
            l2 = float(loss(z))
            row.append(l2)
            keys.append((l1+max(l1,l2),l1,i,j))
            if (i,j)==(pick.i,pick.j):
                np.testing.assert_array_equal(z, pick.pesos)
                np.testing.assert_array_equal(v2, pick.momento)
        l2s.append(row)
    assert min(keys)==(pick.coste,l1s[pick.i],pick.i,pick.j)
    l1, losses = l1s[pick.i], l2s[pick.i]
    old, alt, ties = tie(l1,losses)
    assert old == pick.j and 1<=evaluated<=3
    assert min((cost,first,i,l2s[i][j],j) for cost,first,i,j in keys)[2:] == (
        pick.i, losses[alt], alt)
    result = dict(first=pick.i, second=old, tie_count=ties, second_by_loss=alt,
                  strict_double=int(losses[2] < min(losses[:2])),
                  l2_gap=losses[old]-losses[alt], routes=pick.rutas,
                  extra_probes=3-evaluated)
    for i in range(3):
        result['l1_'+str(i)] = l1s[i]
        for j in range(3):
            result[f'l2_{i}_{j}'] = l2s[i][j]
    return result


def audit():
    original = load(ROOT/'datos/rutas.csv.gz')
    lookup = {(r['task'],int(r['fold']),int(r['seed']),int(r['step'])):r for r in original}
    assert len(lookup)==len(original)==600
    out = []
    for row in load(ROOT/'datos/steps.csv.gz'):
        if row['method']!='JM-ProMo A*' or row['phase']!='test':
            continue
        task, fold, seed = row['task'], int(row['fold']), int(row['seed'])
        def check(t, args, pick):
            ref = lookup.pop((task,fold,seed,t))
            assert (pick.i,pick.j,pick.rutas)==tuple(int(ref[k]) for k in ('first','second','complete'))
            out.append(dict(task=task,fold=fold,seed=seed,step=t,**inspect(args,pick)))
        ds = data(task,fold)[0]
        r = simular(ds,'JM-ProMo A*',seed,float(row['lr']),2,auditor=check)
        assert abs(r['ce']-float(row['ce']))<1e-9 and r['acc']==float(row['acc'])
    assert not lookup
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = audit()
    guardar(args.out/'coste.csv.gz',rows)
    print('Estados auditados',len(rows))
