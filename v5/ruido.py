"""Sensibilidad exploratoria posterior. Nunca selecciona tasas con la prueba."""
from v5.estudio import np, datos, run, argparse, Path, ProcessPoolExecutor, save


def repetir(job):
    fold, draw = job
    ds,_=datos('Digits-MLP',fold)
    y=ds[0][1]
    rng=np.random.default_rng(106000+fold*10+draw)
    ix=rng.choice(len(y),round(.2*len(y)),replace=False)
    y[ix]=(y[ix]+rng.integers(1,10,len(ix)))%10
    rows=[]
    for lr in (.03,.1,.3,.6):
        for seed in range(310,313):
            for method in ('V4.1','V5.0','V5.1'):
                res=run(ds,method,seed,lr,2)
                rows.append(dict(fold=fold,draw=draw,method=method,seed=seed,
                                 lr=lr,acc=res['acc'],ce=res['ce']))
    return rows


if __name__=='__main__':
    from gzip import open as gzopen
    import csv
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/v5'))
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results=[r for rows in pool.map(repetir,[(i,j) for i in range(5) for j in range(5)]) for r in rows]
    with gzopen(args.out/'ruido.csv.gz','wt',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

