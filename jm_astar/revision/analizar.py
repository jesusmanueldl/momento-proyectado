"""Verifica la selección por validación, genera contrastes y cuenta empates."""
from .controles import ROOT, OUT, TASKS, OTHER, N, seeds, load, Path, argparse
from .coste import tie
from statistics import mean
from collections import defaultdict
import csv
import math


def save(folder, name, rows):
    with open(folder/name,'w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def gather(folder):
    # (estudio, tarea, método) -> (pliegue, semilla) -> tasa, exactitud, pérdida
    data = defaultdict(dict)
    def add(study, task, method, r):
        block = data[study,task,method]
        key = int(r['fold']), int(r['seed'])
        assert key not in block
        block[key] = tuple(float(r[s]) for s in ('lr','acc','ce'))
        assert all(map(math.isfinite,block[key]))

    for study, path in [('activacion','activacion/datos/steps.csv.gz'),
                        ('inicial','datos/steps.csv.gz'),('replica','datos/replica.csv.gz')]:
        for row in load(ROOT/path):
            if row.get('phase','test')!='test':
                continue
            method = {'JM-ProMo A*':'Periodica','Sin buscar':'SinBusquedaCompartida'}.get(
                row['method'],row['method'])
            assert int(row.get('steps',N))==N
            add(study,row.get('task','Digits-CNN'),method,row)

    controls = load(folder/'controles.csv.gz')
    val = defaultdict(dict)
    choices = {}
    for r in controls:
        assert int(r['steps'])==N
        if r['phase']=='val':
            key = r['study'],r['task'],r['method'],int(r['fold'])
            item = float(r['lr']),int(r['seed'])
            assert item not in val[key] and r['selection']=='propia'
            val[key][item] = float(r['ce'])
    assert len(val)==30
    for key, vals in val.items():
        vs = seeds(key[0])[0]
        assert set(vals)=={(r,s) for r in OTHER for s in vs}
        choices[key] = min(OTHER,key=lambda rate:mean(vals[rate,s] for s in vs))

    for r in controls:
        if r['phase']=='val':
            continue
        assert r['phase']=='test'
        study, task, method, fold = r['study'],r['task'],r['method'],int(r['fold'])
        if r['selection']=='propia':
            source = 'inicial' if study=='replica' else study
            assert float(r['lr'])==choices[source,task,method,fold]
        else:
            assert study=='activacion' and method=='Nesterov' and r['selection']=='proyectada'
            method='NesterovCompartida'
        add(study,task,method,r)
    assert len(controls)==720+sum(r['selection']=='proyectada' for r in controls)
    for study,task in TASKS+[('replica','Digits-CNN')]:
        used = range(830,840) if study=='replica' else seeds(study)[1]
        expected = {(k,s) for k in range(5) for s in used}
        if study=='activacion':
            for k in sorted(expected):
                target = data[study,task,'SinBusqueda'][k][0]
                ref = data[study,task,'Nesterov'][k]
                shared = data[study,task,'NesterovCompartida']
                if target==ref[0]:
                    shared[k]=ref
                assert shared[k][0]==target
        if study=='replica':
            for k in expected:
                assert data[study,task,'SinBusquedaCompartida'][k][0]==data[study,task,'Periodica'][k][0]
        for name in ('Nesterov','AdamW','Periodica','SinBusqueda'):
            assert set(data[study,task,name])==expected
        assert all(set(values)==expected for (s,t,m),values in data.items() if (s,t)==(study,task))
    return data


def compare(folder, data):
    folds, summary, comparisons = [], [], []
    for (study,task,method),obs in sorted(data.items()):
        metrics = []
        for k in range(5):
            samples = [v for (f,_),v in obs.items() if k==f]
            assert len({r[0] for r in samples})==1
            metrics.append((mean(r[1] for r in samples), mean(r[2] for r in samples)))
            folds.append(dict(study=study,task=task,method=method,fold=k,
                rate=samples[0][0],acc=metrics[-1][0],ce=metrics[-1][1]))
        summary.append(dict(study=study,task=task,method=method,n=len(obs),
            acc=mean(x for x,_ in metrics),ce=mean(x for _,x in metrics)))
        if method not in ('Periodica','Conflicto','SinBusqueda'):
            continue
        for (s,t,ref),baseline in sorted(data.items()):
            if (s,t)!=(study,task) or method==ref:
                continue
            diff = [mean(100*(obs[k][1]-baseline[k][1]) for k in obs if k[0]==f) for f in range(5)]
            comparisons.append(dict(study=study,task=task,method=method,reference=ref,
                pp=mean(diff),wins=sum(x>1e-10 for x in diff),
                delta_ce=mean(obs[k][2]-baseline[k][2] for k in obs)))
    for name, rows in [('pliegues.csv',folds),('resumen.csv',summary),('contrastes.csv',comparisons)]:
        save(folder,name,rows)


def costs(folder):
    states = load(folder/'coste.csv.gz')
    original = load(ROOT/'datos/rutas.csv.gz')
    assert len(states)==len(original)==600
    for r, ref in zip(states,original):
        assert all(r[k]==ref[k] for k in ('task','fold','seed','step','first','second'))
        assert int(r['routes'])==int(ref['complete'])
        i = int(r['first'])
        costs = []
        for a in range(3):
            y = float(r[f'l1_{a}'])
            values = [float(r[f'l2_{a}_{j}']) for j in range(3)]
            costs.extend((y+max(y,x),y,a,j) for j,x in enumerate(values))
        assert min(costs)[2:]==(i,int(r['second']))
        losses = [float(r[f'l2_{i}_{j}']) for j in range(3)]
        old,alt,n = tie(float(r[f'l1_{i}']),losses)
        assert (old,alt,n)==tuple(int(r[k]) for k in ('second','second_by_loss','tie_count'))
        assert int(r['strict_double'])==int(losses[2]<min(losses[:2]))
        assert float(r['l2_gap'])==losses[old]-losses[alt]
    rows = []
    for task in ('Digits-CNN','Digits-MLP','Total'):
        group = [r for r in states if task=='Total' or r['task']==task]
        counts = [sum(int(r['second'])==a for r in group) for a in range(3)]
        rows.append(dict(task=task,n=len(group),unit=counts[0],half=counts[1],double=counts[2],
             tied=sum(int(r['tie_count'])>1 for r in group),
             changed=sum(r['second']!=r['second_by_loss'] for r in group),
             best_double=sum(int(r['strict_double']) for r in group),
             extra=sum(int(r['extra_probes']) for r in group),
             mean_gap=mean(float(r['l2_gap']) for r in group)))
    save(folder,'empates.csv',rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    out = cli.parse_args().out
    compare(out,gather(out))
    costs(out)
