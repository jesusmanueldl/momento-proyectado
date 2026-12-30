"""Control posterior con diez semillas nuevas. Congela las tasas tras validar."""
from .estudio import (Path, argparse, ProcessPoolExecutor, csv, gzip, data, simular,
                      guardar, METODOS, np)
from experimento import run


def prueba(args):
    fold, rates = args
    ds,_ = data('Digits-CNN',fold)
    out=[]
    for seed in range(830,840):
        for m in np.random.default_rng(fold+seed).permutation((*METODOS,'Sin buscar')).tolist():
            # Para medir la planificación se fija la misma tasa en todos los
            # controles de la dirección proyectada. AdamW mantiene la suya.
            lr=rates['AdamW'] if m=='AdamW' else rates['JM-ProMo A*']
            if m=='Sin buscar':
                result=run(ds,'V4.1',seed,lr,2)
            else:
                result=simular(ds,m,seed,lr,2)
            out.append(dict(fold=fold,seed=seed,method=m,lr=lr,acc=result['acc'],ce=result['ce']))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=Path('replica/astar'))
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    with gzip.open(args.out/'steps.csv.gz','rt',encoding='utf8') as f:
        val=[r for r in csv.DictReader(f) if r['task']=='Digits-CNN' and r['phase']=='val']
    jobs=[]
    for fold in range(5):
        rates={}
        for m in METODOS:
            values={}
            for row in val:
                if row['method']==m and int(row['fold'])==fold:
                    values.setdefault(float(row['lr']),[]).append(float(row['ce']))
            assert len(values)==7 and all(len(x)==2 for x in values.values())
            rates[m]=min(values,key=lambda x:np.mean(values[x]))
        jobs.append((fold,rates))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=[r for part in pool.map(prueba,jobs) for r in part]
    guardar(args.out/'replica.csv.gz',records)
