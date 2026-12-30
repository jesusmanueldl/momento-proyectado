"""Repetición a pasos fijos y comparación de los dos momentos de activación."""
from .ensayo import (np, math, N, WD, net, dir_global, buscar, train, indices, dataset,
                     SEEDS, MS, METHODS, guardar, Path, OUT, csv, gzip, argparse,
                     ProcessPoolExecutor)


def block(fn, start, when, p, v, rate, train_set, ids):
    """Simular 40 pasos completos sin consultar validación."""
    batches, probes, _ = ids
    x, y = train_set

    def get(ix):
        return x[ix], y[ix]

    def lr(t):
        return rate*.5*(1+math.cos(math.pi*(t/N)))

    t = start
    while t < start+40:
        g = fn(p, get(batches[t]), True)
        if t == when:
            probe = get(probes[t])
            b = get(batches[t+1])
            pick = buscar(p, v, g, dir_global, lambda w: fn(w, b, True),
                          lambda w: float(np.mean(fn(w, probe)[0])), lr(t), lr(t+1), WD)
            p, v = pick.pesos, pick.momento
            t += 2
        else:
            d, v = dir_global(g, v)
            p = (1-lr(t)*WD)*p-lr(t)*d
            t += 1
    return p, v


def paired(task, ds, ids, rate, snapshots):
    x, y = ds[0]
    fn = net.conv if task == 'Digits' else net.forward
    for t in range(40, N, 40):
        p, v, when = snapshots[t]
        ix = ids[0][t]
        g = fn(p, (x[ix], y[ix]), True)
        dot = float(g @ v)
        c = int(dot < 0)
        assert when == (t if c else t+20)
        values = []
        for k in (t, t+20):
            w, memory = block(fn, t, k, p, v, rate, ds[0], ids)
            if k == when:
                for real, other in zip(snapshots[t+40][:2], (w, memory)):
                    np.testing.assert_allclose(real, other, rtol=1e-10, atol=1e-10)
            values.append(float(np.mean(fn(w, ds[1])[0])))
        b = values[1]-values[0]
        yield dict(t=t, dot=dot, conflict=c, early_ce=values[0], late_ce=values[1],
                   benefit=b, gain=(2*c-1)*b/2)


def replay(job):
    task, fold, rows = job
    ds = dataset(task, fold)
    blocks = []
    assert len(rows) == len(METHODS)*len(SEEDS)
    for row in rows:
        m, seed, lr = row['method'], int(row['seed']), float(row['lr'])
        states = {}

        def capture(t, p, v, when):
            states[t] = p.copy(), v.copy(), when

        ids = indices(len(ds[0][1]), seed, N)
        res = train(task, ds, ids, m, seed, lr, 2,
                    observe=capture if m == 'Conflicto' else None)
        for key in ('steps', 'acc', 'plans', 'early', 'extra_grad', 'probes', 'ce'):
            assert abs(res[key]-float(row[key])) < 1.e-9, (task, fold, m, seed, key)
        if m == 'Conflicto':
            for info in paired(task, ds, ids, lr, states):
                blocks.append(dict(task=task, fold=fold, seed=seed, lr=lr, **info))
    print(task, fold, 'verificadas', len(rows), 'pares', len(blocks), flush=True)
    return blocks


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    with gzip.open(args.out/'steps.csv.gz', 'rt', encoding='utf8') as f:
        tests = [r for r in csv.DictReader(f) if r['phase'] == 'test']
    jobs = [(task, fold, [r for r in tests if r['task'] == task and int(r['fold']) == fold])
            for task in MS for fold in range(5)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = [r for group in pool.map(replay, jobs) for r in group]
    assert len(records) == 500
    guardar(args.out/'bloques.csv.gz', records)
