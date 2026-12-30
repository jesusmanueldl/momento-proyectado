"""Repetición posterior en la trayectoria elegida, sin modificar el entrenamiento."""
from v5.estudio import (np, net, N, WD, JMProMo, datos, batches, loss, math,
                        Path, argparse, ProcessPoolExecutor)
from jm_promo import componentes


def revisar(args):
    task, fold, seed, lr, original = args
    ds, _ = datos(task, fold)
    train = ds[0]
    x, y = train
    cnn = x.ndim == 3
    fn = net.conv if cnn else net.forward
    p = net.init(seed)[0] if cnn else net.initial(x.shape[1], int(y.max())+1, seed)[0]
    cut = net.L if cnn else (x.shape[1]+1)*net.H
    sections = (slice(0,cut),slice(cut,None))
    opt = JMProMo((cut,))
    bs,_ = batches(train, seed, N)
    indices,_ = batches((np.arange(len(y)), y), seed, N)
    rng = np.random.default_rng(97000+seed+100*fold)
    out = []
    for t,b in enumerate(bs):
        g = fn(p,b,True)
        rate = lr*.5*(1+math.cos(math.pi*t/N))
        before = opt.velocity if t else np.zeros_like(p)
        count = opt.oportunidades
        w = opt.step(p,g,rate)
        if count != opt.oportunidades:
            a, local, _, _ = componentes(g,before,sections,.9)
            u = (1-rate*WD)*p-rate*a
            v = (1-rate*WD)*p-rate*local
            choose = opt.score > 0
            assert np.array_equal(w,v if choose else u)
            available = np.setdiff1d(np.arange(len(y)),indices[t][0])
            ix = rng.choice(available,24,replace=False)
            assert not np.intersect1d(ix,indices[t][0]).size
            probe = x[ix], y[ix]
            def delta(batch):
                return float(np.mean(loss(v,batch,cnn))-np.mean(loss(u,batch,cnn)))
            out.append((task, fold, seed, t, int(choose), opt.score,
                        delta(b), delta(probe), float(g@(local-a))))
        p = w
    assert abs(float(np.mean(loss(p,ds[2],cnn)))-original)<1.e-9
    return out


if __name__ == '__main__':
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/v5'))
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    test = pd.read_csv(args.out/'steps.csv.gz',float_precision='round_trip')
    rows = test.query("phase=='test' and method=='V5.1'")
    assert len(rows)==175
    jobs = list(rows[['task','fold','seed','lr','ce']].itertuples(index=False,name=None))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        obs=[row for part in pool.map(revisar,jobs) for row in part]
    assert len(obs)==rows.opportunities.sum()
    df = pd.DataFrame(obs, columns=['task','fold','seed','step','choose','score',
                                    'delta_batch','delta_probe','alignment'])
    for task,part in df.groupby('task'):
        part.to_csv(args.out/f'diagnostico_{task}.csv.gz',index=False)

