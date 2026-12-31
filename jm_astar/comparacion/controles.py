"""Control que quita solo la proyección, con el entrenador original (activacion.ensayo.train).

Desde la raíz: python -m jm_astar.comparacion.controles SALIDA.csv {steps|cpu|largo} PROCESOS
Nesterov = SinBusqueda con g+mu*v' (sin proyectar). Nesterov+A* = Periodica con esa dirección.
Para medir con reloj usar un solo proceso y ninguna otra carga.
"""
import sys, csv
from ..activacion import ensayo as E
from concurrent.futures import ProcessPoolExecutor
np = E.np
MODO = sys.argv[2]
PROY = E.dir_global


def nesterov(g, v):
    v1 = .9*v+g
    return g+.9*v1, v1


NUEVOS = {'Nesterov': ('SinBusqueda', nesterov), 'Nesterov+A*': ('Periodica', nesterov)}
METODOS = {'steps': ('Nesterov', 'Nesterov+A*'), 'cpu': (*E.METHODS, *NUEVOS),
           'largo': ('AdamW', 'Nesterov', 'SinBusqueda', 'Periodica')}[MODO]
TAREAS = ('MNIST5k',) if MODO == 'largo' else ('MNIST5k', 'Digits')
PRUEBA = range(920, 925) if MODO == 'largo' else range(920, 930)
PASOS = 960 if MODO == 'largo' else 240


def correr(task, ds, ids, m, s, lr, split):
    base, E.dir_global = NUEVOS.get(m, (m, PROY))
    E.N = PASOS
    r = E.train(task, ds, ids, base, s, lr, split, MODO == 'cpu')
    r['method'] = m
    return r


def job(a):
    np.seterr(all='ignore')
    task, fold = a
    ds = E.dataset(task, fold)
    prep = lambda s: E.indices(len(ds[0][1]), s, 4000 if MODO == 'cpu' else PASOS)
    rng = np.random.default_rng(5100+fold)
    rows, L = [], {}
    for s in (910, 911):
        ids = prep(s)
        ts = [(m, r) for m in METODOS for r in (E.ADAM if m == 'AdamW' else E.OTHER)]
        rng.shuffle(ts)
        for m, r in ts:
            r = float(r)
            q = correr(task, ds, ids, m, s, r, 1)
            L.setdefault((m, r), []).append(q['ce'])
            rows.append(dict(task=task, budget=MODO, fold=fold, phase='val', **q))
    best = {m: min((np.mean(v), r) for (k, r), v in L.items() if k == m)[1] for m in METODOS}
    for s in PRUEBA:
        ids = prep(s)
        for m in rng.permutation(METODOS).tolist():
            rows.append(dict(task=task, budget=MODO, fold=fold, phase='test', **correr(task, ds, ids, m, s, best[m], 2)))
    print(task, fold, best, flush=True)
    return rows


if __name__ == '__main__':
    J = [(t, f) for t in TAREAS for f in range(5)]
    with ProcessPoolExecutor(int(sys.argv[3])) as ex:
        R = [r for q in ex.map(job, J) for r in q]
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
