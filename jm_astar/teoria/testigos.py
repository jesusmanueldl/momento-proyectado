"""Reconstruye solo los estados con excepciones terminales en ramas perdedoras."""
from .simular import (A, CASES, OUT, ROOT, argparse, Path, data, indices, simular,
                      extra_indices, net, load, tree, minimos, product)
from .analizar import write
from collections import defaultdict


def reconstruct(folder):
    selected = defaultdict(list)
    for m,h in CASES:
        for r in load(folder/f'm{m}_h{h}.csv.gz'):
            if int(r['local_exceptions']):
                selected[r['task'],int(r['fold']),int(r['seed']),int(r['step'])].append(r)
    states = {k[:3] for k in selected}
    results = []
    for row in load(ROOT/'datos/steps.csv.gz'):
        task, fold, seed = row['task'],int(row['fold']),int(row['seed'])
        if (task,fold,seed) not in states or row['method']!='JM-ProMo A*' or row['phase']!='test':
            continue
        ds,_ = data(task,fold)
        x,y = ds[0]
        _,probes,_ = indices(len(y),seed,240)
        rate = float(row['lr'])
        fn = net.conv if task=='Digits-CNN' else net.forward
        def check(t,args,pick):
            subset = selected.pop((task,fold,seed,t),[])
            if not subset:
                return
            extra = extra_indices(len(y),probes[t],fold,seed,t)
            vals = tree(args,fn,[(x[j],y[j]) for j in extra],rate,t)
            for r in subset:
                m,h = int(r['m']),int(r['h'])
                count = 0
                for p in product(range(m),repeat=h-1):
                    peak = max(vals[p[:i]] for i in range(1,h))
                    losses = [vals[p+(a,)] for a in range(m)]
                    clipped = [max(peak,l) for l in losses]
                    j = min(range(m),key=lambda a:clipped[a])
                    if j in minimos(A[:m]):
                        continue
                    count += 1
                    gap = min(clipped[i] for i in minimos(A[:m]))-clipped[j]
                    assert gap>=0 and min(clipped[:j])>clipped[j]
                    results.append(dict(task=task,fold=fold,seed=seed,step=t,m=m,h=h,
                        prefix='.'.join(map(str,p)),factor=A[j],previous=vals[p],peak=peak,
                        gap=gap,**{f'loss_{i}':losses[i] if i<m else '' for i in range(5)}))
                assert count==int(r['local_exceptions'])
        simular(ds,'JM-ProMo A*',seed,rate,2,auditor=check)
    assert not selected
    if results:
        write(folder,'excepciones.csv',results)
    print('Excepciones locales',len(results))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    reconstruct(cli.parse_args().out)
