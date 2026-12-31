"""Regenerar la figura y las tablas de los siete diseños desde sus registros."""
from .simular import CASES, ROOT, OUT, A, Path, argparse, minimos, load
import csv
from collections import Counter


def write(folder, name, rows):
    with (folder/name).open('w',newline='',encoding='utf8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return tuple(row[s] for s in ('task','fold','seed','step'))


def analyze(folder):
    historic = {key(r):r for r in load(ROOT/'datos/rutas.csv.gz')}
    assert len(historic)==600
    results, factors = [], []
    for m,h in CASES:
        records = load(folder/f'm{m}_h{h}.csv.gz')
        assert len(records)==600 and {key(r) for r in records}==set(historic)
        valid = set(minimos(A[:m]))
        for r in records:
            assert (int(r['m']),int(r['h']))==(m,h)
            indices = tuple(map(int,r['route'].split('.')))
            assert len(indices)==h and min(indices)>=0 and max(indices)<m
            assert int(r['change'])==(indices[0]!=int(r['greedy']))
            assert int(r['terminal_nonrecord'])==(indices[-1] not in valid)
            assert int(r['interior_nonrecord'])==any(j not in valid for j in indices[1:-1])
            assert int(r['last_tie'])==(indices[-1]!=int(r['last_alt']))
            assert 1<=int(r['leaves'])<=m**h
            assert h<=int(r['expanded'])<=(m**h-1)//(m-1)
            # Algunos prefijos se consultan y se podan antes de expandirlos.
            assert int(r["expanded"])-1+int(r["leaves"]) <= int(r["queries"]) <= m*int(r["expanded"])
            assert 0<=float(r['inner_only_gap'])<=float(r['restricted_gap'])
            assert 0<=float(r['terminal_gap'])<=float(r['restricted_gap'])
            assert int(r['local_exceptions'])<=m**(h-1)
            if (m,h)==(3,2):
                ref = historic[key(r)]
                assert indices==(int(ref['first']),int(ref['second']))
                assert int(r['leaves'])==int(ref['complete'])
                assert int(r['expanded'])==int(ref['expanded'])+1
        for task in ('Digits-CNN','Digits-MLP','Total'):
            d = [r for r in records if r['task']==task or task=='Total']
            n = len(d)
            def count(k):
                return sum(int(r[k]) for r in d)
            def positive(k):
                return sum(float(r[k])>0 for r in d)
            leaves, exp = n*m**h, n*(m**h-1)//(m-1)
            results.append(dict(task=task,m=m,h=h,n=n,full_leaves=leaves,leaves=count('leaves'),
               saved_pct=100*(1-count('leaves')/leaves),prefixes=count('expanded'),
               full_prefixes=exp,queries=count('queries'),mean_queries=count('queries')/n,
               change=count('change'),safe=count('safe'),last_tie=count('last_tie'),
               terminal_nonrecord=count('terminal_nonrecord'),interior_nonrecord=count('interior_nonrecord'),
               sampled_violation=count('sampled_violation'),terminal_worse=positive('terminal_gap'),
               restricted_changed=count('restricted_changed'),restricted_worse=positive('restricted_gap'),
               inner_only_worse=positive('inner_only_gap'),
               max_inner_gap=max(float(r['inner_only_gap']) for r in d),
               all_last_prefixes=n*m**(h-1),local_exceptions=count('local_exceptions')))
            for i in range(h):
                use = Counter(int(r['route'].split('.')[i]) for r in d)
                for a in range(m):
                    factors.append(dict(task=task,m=m,h=h,position=i+1,factor=A[a],
                                        eligible_under_qc=int(a in valid) if i==h-1 else '',
                                        selected=use[a]))
    write(folder,'resumen.csv',results)
    write(folder,'factores.csv',factors)
    return [r for r in results if r['task']=='Total']


def draw(folder,d):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig=plt.figure(figsize=(12,6.8),facecolor='#fbfcfe')
    ink='#152f48'
    blue='#49677f'
    green='#006b63'
    orange='#a0451f'
    def label(x,y,s,size,bold=False,color=ink,align='left'):
        fig.text(x,y,s,ha=align,va='center',fontsize=size,color=color,
                 fontweight='bold' if bold else 'normal')
    label(.045,.933,'Un factor descartable al final puede ser útil antes',21,True)
    label(.045,.867,'600 estados por fila · CNN y MLP en Digits · la poda por cota conservó las 4,200 rutas óptimas elegidas.',11,False,blue)
    label(.045,.757,'Factores',11,True)
    label(.16,.757,'Pasos',11,True)
    label(.288,.778,'Empeoró el coste al excluir factores¹',11,True)
    label(.288,.723,'Al final',10,True,green)
    label(.427,.723,'Solo en el interior',10,True,orange)
    label(.722,.778,'Trabajo de la búsqueda exacta',11,True)
    label(.722,.723,'Hojas omitidas',10,True,blue)
    label(.884,.723,'Sondas²',10,True,blue)
    for i,r in enumerate(d):
        y=.65-i*.072-(.037 if i>=4 else 0)
        label(.061,y,str(r['m']),12,True)
        label(.18,y,str(r['h']),12,True)
        label(.305,y,str(r['terminal_worse']),12,True,green)
        v=r['inner_only_worse']
        label(.427,y,str(v) if r['h']>2 else '—',12,True,orange)
        if v:
            fig.add_artist(FancyBboxPatch((.46,y-.013),.206*v/40,.026,
                        transform=fig.transFigure,boxstyle='round,pad=0.001,rounding_size=.003',
                        color=orange,linewidth=0))
        label(.741,y,f"{r['saved_pct']:.2f} %",12,True)
        label(.885,y,f"{r['mean_queries']:.2f}",12,True)
    label(.045,.112,'¹ Casos en que quitar ×2, o ×2 y ×4 en la malla de cinco, elevó el mínimo. El interior excluye el primer y el último paso.',10,False,blue)
    label(.045,.061,'² Evaluaciones medias de la pérdida de la sonda por estado. Los porcentajes de hojas se refieren al árbol de cada fila.',10,False,blue)
    fig.savefig(folder/'horizontes.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    folder=cli.parse_args().out
    summary=analyze(folder)
    for r in summary:
        print(r['m'],r['h'],r['n'],r['inner_only_worse'],r['local_exceptions'])
    draw(folder,summary)
