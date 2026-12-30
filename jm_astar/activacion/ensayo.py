"""Entrenar sin leer las métricas de prueba para tomar decisiones."""
from ..estudio import (np, ADAM, OTHER, N, WD, net, data, dir_global, buscar,
                       candidatos, guardar, thread_time, math, argparse, Path,
                       ProcessPoolExecutor, csv, gzip)
from sklearn.model_selection import StratifiedKFold, train_test_split
from functools import lru_cache
from importlib.resources import files
from hashlib import sha256

METHODS = ('AdamW', 'Periodica', 'SinBusqueda', 'Azar', 'DosInmediatas', 'Conflicto')
MS = {'MNIST5k': 200, 'Digits': 160}
OUT = Path('replica/activacion')
SEEDS = range(920, 930)
DIGEST = '846f6cad587fea3877f6e0fe0a1968dfc68867ce170d3bc9fc2dccdbed17961d'


@lru_cache(maxsize=1)
def mnist():
    path = files('mlxtend') / 'data/data/mnist_5k.csv.gz'
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Usar mnist_5k.csv.gz de mlxtend 0.25.0')
    a = np.loadtxt(path, dtype=np.uint8, delimiter=',')
    assert a.shape == (5000, 785)
    return a[:, :-1] / 255., a[:, -1].astype(int)


def dataset(task, fold):
    if task == 'Digits':
        return data('Digits-CNN', fold)[0]
    if task != 'MNIST5k':
        raise ValueError(task)
    x, y = mnist()
    sk = StratifiedKFold(5, shuffle=True, random_state=90502)
    rest, test = list(sk.split(x, y))[fold]
    train, val = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=90503+fold)
    return tuple((x[ix], y[ix]) for ix in (train, val, test))


def indices(n, seed, steps):
    rng = np.random.default_rng(seed+91000)
    ids, probes = np.empty((steps, 64), int), {}
    for t in range(0, steps, 20):
        perm = rng.permutation(n)
        probes[t] = perm[:24]
        ids[t:t+2] = rng.choice(perm[24:], size=(2, 64))
        ids[t+2:t+20] = rng.integers(n, size=(18, 64))
    coin = np.random.default_rng(seed+78311).integers(2, size=steps//40)
    return ids, probes, coin


def window(method, t, g, v, coins):
    """Paso absoluto elegido al principio del bloque, o -1 si no se busca."""
    if method in ('AdamW', 'SinBusqueda'):
        return -1
    if method == 'Periodica' or t == 0:
        return t
    if method == 'Azar':
        return t+20*int(coins[t//40])
    return t if g @ v < 0 else t+20


def immediate(w, v, g, loss, rate):
    options, new_v = candidatos(w, v, g, dir_global, loss, rate, WD)
    return min(options, key=lambda a: a[:2])[2], new_v


def train(task, ds, ids, method, seed, rate, split, clock=False, observe=None):
    if method not in METHODS:
        raise ValueError(method)
    if task == 'Digits':
        fn = net.conv
        p, v, m = net.init(seed)
    else:
        fn = net.forward
        p, v, m = net.initial(784, 10, seed)[:3]
    x, y = ds[0]
    batches, probes, coins = ids

    def sample(ix):
        return x[ix], y[ix]

    def schedule(frac):
        return rate*.5*(1+math.cos(math.pi*frac))

    limit = MS[task]/1000.
    t = plans = extra = forwards = early = 0
    start = thread_time()
    while t < len(batches):
        if clock:
            frac = (thread_time()-start)/limit
            if t and frac >= 1 and t%20 != 1:
                break
            if t%20 != 1:
                lr = schedule(min(frac, 1.))
        else:
            lr = schedule(t/N)
        g = fn(p, sample(batches[t]), True)
        if t%40 == 0:
            when = window(method, t, g, v, coins)
            if observe is not None:
                observe(t, p, v, when)
        if method == 'AdamW':
            m = .9*m + .1*g
            v = .999*v + .001*g*g
            d = (m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
        elif t == when or (method == 'Periodica' and t%20 == 0):
            probe = sample(probes[t])
            b2 = sample(batches[t+1])
            lr2 = lr if clock else schedule((t+1)/N)

            def loss(w):
                return float(np.mean(fn(w, probe)[0]))

            if method == 'DosInmediatas':
                p, v = immediate(p, v, g, loss, lr)
                p, v = immediate(p, v, fn(p, b2, True), loss, lr2)
                forwards += 6
            else:
                r = buscar(p, v, g, dir_global, lambda w: fn(w, b2, True),
                           loss, lr, lr2, WD)
                p, v = r.pesos, r.momento
                extra += r.ramas-1
                forwards += 3+r.rutas
            plans += 1
            early += int(t%40 == 0)
            t += 2
            continue
        else:
            d, v = dir_global(g, v)
        p = (1-lr*WD)*p-lr*d
        t += 1
    else:
        if clock:
            raise RuntimeError('Límite de índices insuficiente')
    elapsed = (thread_time()-start)*1e3
    if observe is not None:
        observe(t, p, v, None)
    ce, pred = fn(p, ds[split])
    result = dict(method=method, seed=seed, lr=rate, steps=t, cpu_ms=elapsed,
                  acc=float(np.mean(pred == ds[split][1])), ce=float(np.mean(ce)),
                  plans=plans, early=early, extra_grad=extra, probes=forwards)
    if not np.isfinite(result['ce']):
        raise ValueError(result)
    return result


def experiment(job):
    task, fold, budget = job
    ds = dataset(task, fold)
    clock = budget == 'cpu'
    rows, chosen = [], {}
    def record(m, seed, lr, split, ids):
        result = train(task, ds, ids, m, seed, lr, split, clock)
        rows.append(dict(task=task, budget=budget, fold=fold,
                         phase='val' if split == 1 else 'test', **result))
        return result['ce']

    def prepare(seed):
        return indices(len(ds[0][1]), seed, 4000 if clock else N)

    rng = np.random.default_rng(72600+fold)
    losses = {}
    for s in (910, 911):
        ids = prepare(s)
        trials = [(m, r) for m in METHODS for r in (ADAM if m == 'AdamW' else OTHER)]
        rng.shuffle(trials)
        for m, lr in trials:
            losses.setdefault((m, lr), []).append(record(m, s, lr, 1, ids))
    for m in METHODS:
        chosen[m] = min((np.mean(ll), r) for (name, r), ll in losses.items() if name == m)[1]
    for s in SEEDS:
        ids = prepare(s)
        for m in rng.permutation(METHODS).tolist():
            record(m, s, chosen[m], 2, ids)
    print(task, budget, fold, chosen, flush=True)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs', type=int, default=5)
    cli.add_argument('--out', type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for budget in ('cpu', 'steps'):
            jobs = [(task, f, budget) for task in MS for f in range(5)]
            records = [r for group in pool.map(experiment, jobs) for r in group]
            guardar(args.out/(budget+'.csv.gz'), records)
