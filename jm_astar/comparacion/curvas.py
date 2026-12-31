"""Pérdida de prueba durante 240 pasos en MNIST 5k, con las tasas ya elegidas en validación.

Desde la raíz: python -m jm_astar.comparacion.curvas SALIDA.csv
Comprueba que el final de AdamW y JM-ProMo A* coincide con los datos publicados.
"""
import sys, math
import pandas as pd
from ..activacion import ensayo as E
from concurrent.futures import ProcessPoolExecutor
np = E.np; T = 240
PTS = set(range(0, 21, 2)) | set(range(20, 241, 5))
pub = pd.read_csv('jm_astar/activacion/datos/steps.csv.gz')
pub = pub[(pub.phase == 'test') & (pub.task == 'MNIST5k')]


def nest(g, v):
    v1 = .9*v+g; return g+.9*v1, v1


def curva(ds, ids, m, s, rate):
    fn = E.net.forward; p, v, mm = E.net.initial(784, 10, s)[:3]; X, Y = ds[0]; bs, pr, _ = ids
    lr = lambda t: rate*.5*(1+math.cos(math.pi*t/T)); get = lambda i: (X[i], Y[i]); t = 0; out = []
    D = nest if m == 'Nesterov' else E.dir_global
    def rec():
        if t in PTS:
            ce, pred = fn(p, ds[2]); out.append(dict(method=m, seed=s, t=t, ce=float(np.mean(ce)), acc=float((pred == ds[2][1]).mean())))
    rec()
    while t < T:
        g = fn(p, get(bs[t]), True); a = lr(t)
        if m == 'JM-ProMo A*' and t % 20 == 0:
            b2 = get(bs[t+1]); q = get(pr[t])
            r = E.buscar(p, v, g, D, lambda w: fn(w, b2, True), lambda w: float(np.mean(fn(w, q)[0])), a, lr(t+1), .01)
            p, v = r.pesos, r.momento; t += 2; rec(); continue
        if m == 'AdamW':
            mm = .9*mm+.1*g; v = .999*v+.001*g*g; d = (mm/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        else: d, v = D(g, v)
        p = (1-a*.01)*p-a*d; t += 1; rec()
    return out


def job(f):
    ds = E.dataset('MNIST5k', f); R = []
    for s in range(920, 930):
        ids = E.indices(3000, s, T)
        for m, k in (('AdamW', 'AdamW'), ('JM-ProMo A*', 'Periodica'), ('Nesterov', 'Periodica')):
            lr = float(pub[(pub.fold == f) & (pub.method == k)].lr.iloc[0])
            c = curva(ds, ids, m, s, lr)
            if m != 'Nesterov':
                z = pub[(pub.fold == f) & (pub.method == k) & (pub.seed == s)].iloc[0]
                assert abs(z.ce-c[-1]['ce']) < 1e-8, (f, s, m)
            R += [dict(fold=f, **x) for x in c]
    return R


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex: R = [r for q in ex.map(job, range(5)) for r in q]
    pd.DataFrame(R).to_csv(sys.argv[1], index=False)
