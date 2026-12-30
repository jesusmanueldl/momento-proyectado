"""Contraste independiente con las nueve rutas en cada estado publicado."""
from .estudio import simular, data, guardar, csv, gzip, Path, argparse, np
from .plan import buscar
from time import thread_time_ns
from statistics import median


def enumerar(p,v,g,direction,grad2,loss,lr,lr2,wd):
    d,v1=direction(g,v)
    best=old=None
    for i,a in enumerate((1.,.5,2.)):
        eta=lr*a
        w=(1-eta*wd)*p-eta*d
        l1=loss(w)
        d2,v2=direction(grad2(w),v1)
        for j,b in enumerate((1.,.5,2.)):
            eta2=lr2*b
            z=(1-eta2*wd)*w-eta2*d2
            l2=loss(z)
            key=(l1+max(l1,l2),l1,i,j)
            if best is None or key<best:
                best=key
                final,memory=z,v2
            prev=(l1+l2,l1,i,j)
            if old is None or prev<old:
                old=prev
    return best,final,memory,old


def auditar(folder):
    with gzip.open(folder/'steps.csv.gz','rt',encoding='utf8') as f:
        tests=[r for r in csv.DictReader(f) if r['phase']=='test' and r['method']=='JM-ProMo A*']
    rng=np.random.default_rng(95520)
    checks=[]
    for row in tests:
        task,fold,seed=row['task'],int(row['fold']),int(row['seed'])
        ds,_=data(task,fold)
        def audit(t,args,pick):
            best,p,v,old=enumerar(*args)
            err=abs(best[0]-pick.coste)
            assert err<1.e-9 and best[2:]==(pick.i,pick.j)
            assert np.array_equal(p,pick.pesos) and np.array_equal(v,pick.momento)
            # Repetir sin acumular en el reloj de entrenamiento del estudio.
            durations=[[],[]]
            for _ in range(3):
                for k in rng.permutation(2):
                    fn=(buscar,enumerar)[k]
                    start=thread_time_ns()
                    fn(*args)
                    durations[k].append(thread_time_ns()-start)
            checks.append(dict(task=task,fold=fold,seed=seed,step=t,first=pick.i,second=pick.j,
                greedy=pick.inicial,expanded=pick.ramas,complete=pick.rutas,
                sum_first=old[2],sum_second=old[3],error=err,
                pruned_us=median(durations[0])/1000,full_us=median(durations[1])/1000))
        res=simular(ds,'JM-ProMo A*',seed,float(row['lr']),2,auditor=audit)
        assert abs(res['ce']-float(row['ce']))<1.e-9 and abs(res['acc']-float(row['acc']))<1.e-9
        for k in ('expanded','complete','decisions','changed_first','changed_second'):
            assert res[k]==int(row[k])
    assert len(checks)==600
    guardar(folder/'rutas.csv.gz',checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/astar'))
    auditar(parser.parse_args().out)
