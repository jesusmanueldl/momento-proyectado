"""Compila las mediciones de la búsqueda y de PyTorch, sin reentrenar."""
from pathlib import Path
import argparse
import csv
import gzip
import statistics as st


def poda(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    n=len(rows)
    assert n==600 and len({(r['series'],r['fold'],r['seed'],r['step']) for r in rows})==n
    print('En la CNN NumPy, suma de las dos series')
    for key,base in [('first',3),('full',9),('probe_examples',288),('calls',12)]:
        x=sum(int(r[key]) for r in rows)
        print(key,x,'de',base*n,'variación porcentual',round(100*(x/(n*base)-1),2))
    ratios=[float(r['astar_us'])/float(r['enum_us']) for r in rows]
    print('Mediana A* / enumeración, tiempos de decisión',round(st.median(ratios),5))
    print('Decisiones de A* más rápidas',sum(r<1 for r in ratios),'de',n)
    print('Diferencias con el primer paso inmediato',sum(int(r['changed']) for r in rows))


def report(path):
    with path.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    tests=[r for r in rows if r['phase']=='test']
    assert len({(r['device'],r['parameters'],r['steps']) for r in rows})==1
    print(tests[0]['device'],tests[0]['parameters'],'parámetros,',tests[0]['steps'],'pasos')
    allkeys={(r['fold'],r['seed']) for r in tests}
    assert not set(r['seed'] for r in tests)&set(r['seed'] for r in rows if r['phase']=='val')
    by_method={}
    for name in dict.fromkeys(r['method'] for r in rows):
        group=[r for r in tests if r['method']==name]
        indexed={(r['fold'],r['seed']):r for r in group}
        assert set(indexed)==allkeys and len(indexed)==len(group)
        by_method[name]=indexed
        for fold in set(r['fold'] for r in group):
            val=[r for r in rows if r['phase']=='val' and r['method']==name and r['fold']==fold]
            scores={lr:st.mean(float(r['ce']) for r in val if r['lr']==lr)
                    for lr in dict.fromkeys(r['lr'] for r in val)}
            assert len(scores)==3 and {r['lr'] for r in group if r['fold']==fold}=={min(scores,key=scores.get)}
        def avg(k):
            return st.mean(float(r[k]) for r in group)
        print(name,len(group),'runs, acc %',round(100*avg('acc'),4),'CE',round(avg('ce'),6),
              'ms media',round(1000*avg('seconds'),2),'ms mediana',round(1000*st.median(float(r['seconds']) for r in group),2),
              'MiB máx.',max((float(r['peak_MiB']) for r in group if r['peak_MiB']),default='N/A'))
    if 'Enumerar' in by_method:
        print('Máx. diferencia CE de prueba entre A* y enumeración',
              max(abs(float(r['ce'])-float(by_method['Enumerar'][k]['ce'])) for k,r in by_method['Astar'].items()))
    print('Cambios de A* frente a la elección inmediata en sus estados',
          sum(int(r['changes']) for r in by_method['Astar'].values()),'de',
          sum(int(r['decisions']) for r in by_method['Astar'].values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--poda',type=Path)
    parser.add_argument('--torch',type=Path)
    args=parser.parse_args()
    if not (args.poda or args.torch):
        parser.error('Se requiere --poda o --torch')
    if args.poda:
        poda(args.poda)
    if args.torch:
        report(args.torch)

