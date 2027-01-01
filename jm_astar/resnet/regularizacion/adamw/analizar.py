"""Control 06. Audita los datos originales y reconstruye las comparaciones sin GPU."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

from adamw import LABELS, RATES, SEEDS, WD
from empaquetar import referencias

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'datos'
FILE = DATA / 'Resultados_AdamW_06.zip'
SHA = 'b79433e4638f0ba07ff6f454e04481a0fc07230bece28d74b7582fa0f92a1fcd'
A, B = LABELS.values()
OLD = 'AdamW · tasa 0.0018 · WD 0.01'
JM, BASE, NES = [n+' · WD 0.005' for n in ('JM-ProMo A*','JM sin búsqueda','Nesterov desacoplado')]
N2 = 'Nesterov · L2 0.0005'
ORDER = [NES, BASE, JM, B, A, OLD, N2]
METRICS = ('test_pct','test_ce','val_pct','val_ce')


def check(cond, message):
    if not cond:
        raise ValueError(message)


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def save(name, records):
    with (DATA/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def same(row, expected):
    for k, v in expected.items():
        if isinstance(v, (float,int)):
            ok = math.isclose(float(row[k]), v, abs_tol=1e-12, rel_tol=1e-12)
        else:
            ok = row[k] == v
        check(ok, f'Discrepancia en {k}: {row[k]} vs {v}')


def audit():
    check(hashlib.sha256(FILE.read_bytes()).hexdigest()==SHA, 'ZIP distinto del publicado')
    groups = {key:{} for key in ORDER}
    times, logs, runs = [], [], []
    with ZipFile(FILE) as z, ZipFile(ROOT/'JM_AdamW_06.zip') as lab:
        check(z.testzip() is None and len(z.namelist())==13, 'ZIP incompleto')
        cfg = json.loads(z.read('config.json'))
        files = sorted(p for p in lab.namelist() if p.endswith(('.py','.csv')))
        digest = hashlib.sha256(b''.join(lab.read(p) for p in files)).hexdigest()
        same(cfg, dict(modo='adamw06',codigo=digest,semillas=list(SEEDS),tasas=list(RATES),
                       epocas=30,lote=64,tamanos=[45000,5000,10000],wd=WD,parametros=11173962))
        ref = z.read('referencias.csv')
        check(ref == lab.read('JM_AdamW_06/referencias.csv') == referencias().encode(), 'Referencias distintas')
        for r in rows(ref):
            groups[r['referencia']][int(r['semilla'])] = {k:float(r[k]) for k in METRICS}
        for j,s in enumerate(SEEDS):
            for i in ((0,1) if j%2==0 else (1,0)):
                lr = RATES[i]
                r = json.loads(z.read(f'final_4_{s}_{i}.json'))
                hist = r.pop('hist')
                same(r, dict(metodo='AdamW',lr=lr,semilla=s,wd=WD,fase='final',pasos=21090))
                check(len(hist)==30, 'Faltan épocas')
                for e,h in enumerate(hist,1):
                    same(h,dict(epoca=e,pasos=703,decisiones=[]))
                    check(0 < h['seg'] < math.inf and 0 <= h['val_pct'] <= 100
                          and 0 <= h['val_ce'] < math.inf, 'Época inválida')
                    times.append(h['seg'])
                    logs.append(dict(tasa=lr,semilla=s,**{k:v for k,v in h.items() if k!='decisiones'}))
                same(r,dict(seg=sum(h['seg'] for h in hist),MiB=max(h['MiB'] for h in hist),
                            val_pct=hist[-1]['val_pct'],val_ce=hist[-1]['val_ce']))
                check(0<=r['test_pct']<=100 and 0<=r['test_ce']<math.inf,'Prueba inválida')
                groups[LABELS[lr]][s] = r
                runs.append(r)
        for name,items in [('epocas',logs),('corridas',runs)]:
            for row,item in zip(rows(z.read(name+'.csv')),items,strict=True):
                same(row,item)
        summary = []
        for key in ORDER:
            g = groups[key]
            check(sorted(g)==list(SEEDS),'Semillas distintas')
            summary.append(dict(metodo=key, **{k:mean(r[k] for r in g.values()) for k in METRICS},
                                de_pp=stdev(r['test_pct'] for r in g.values())))
        reported = rows(z.read('medias.csv'))
        check(len(reported)==7,'Medias incompletas')
        for r in summary:
            same(next(x for x in reported if x['metodo']==r['metodo']),r)
        expected = {(lr,s,key) for lr in RATES for s in SEEDS for key in ORDER
                    if key not in (A,B) or (key==A and LABELS[lr]==B)}
        for row in rows(z.read('pares.csv')):
            lr,s,key = float(row['tasa']),int(row['semilla']),row['referencia']
            expected.remove((lr,s,key))
            x,y = groups[LABELS[lr]][s],groups[key][s]
            same(row,dict(delta_pp=x['test_pct']-y['test_pct'],delta_ce=x['test_ce']-y['test_ce'],
                          delta_val_pp=x['val_pct']-y['val_pct']))
        check(not expected, 'Pares incompletos')
    print(f'{len(times)} épocas, {sum(times)/60:.3f} min, {min(times):.3f}–{max(times):.3f} s/época')
    for k in [A,B]:
        print(k,mean(r['seg'] for r in groups[k].values())/30,'s/época')
    return groups, summary, logs, runs


def contrasts(groups):
    result = []
    for a,b in [(A,OLD),(B,A),(B,OLD),(JM,A),(JM,B),(BASE,B),(NES,B),(JM,BASE),(JM,NES)]:
        delta = [groups[a][s]['test_pct']-groups[b][s]['test_pct'] for s in SEEDS]
        diff = {k:mean(groups[a][s][k]-groups[b][s][k] for s in SEEDS) for k in METRICS}
        result.append(dict(primero=a,segundo=b,**{f'pp_{s}':round(d,2) for s,d in zip(SEEDS,delta)},
                           media_pp=mean(delta),de_pp=stdev(delta),delta_ce=diff['test_ce'],
                           delta_val_pp=diff['val_pct'],delta_val_ce=diff['val_ce']))
    return result


def curves(logs):
    prior = rows((ROOT.parents[1]/'datos/curvas.csv').read_bytes())
    control = rows((ROOT.parent/'controles/datos/validacion.csv').read_bytes())
    records = []
    for key in ORDER[:-1]:
        for e in range(1,31):
            if key in [A,B]:
                part = [r for r in logs if LABELS[r['tasa']]==key and r['epoca']==e]
            elif key==OLD:
                part = [r for r in prior if r['metodo']=='AdamW' and int(r['epoca'])==e]
            else:
                part = [r for r in control if r['metodo']==key.split(' · ')[0] and int(r['epoca'])==e]
            check(len(part)==(1 if key in [JM,BASE,NES] else 3), 'Serie incompleta')
            records.append(dict(metodo=key,epoca=e,**{k:mean(float(r[k]) for r in part)
                                                    for k in ['val_pct','val_ce']}))
    return records


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figuras',action='store_true')
    args = parser.parse_args()
    groups,summary,logs,runs = audit()
    series = curves(logs)
    for r in series:
        if r['epoca']==30:
            same(r,{k:mean(v[k] for v in groups[r['metodo']].values()) for k in ['val_pct','val_ce']})
    for name,data in [('resumen',summary),('contrastes',contrasts(groups)),('validacion',series),
                      ('corridas',runs),('epocas',logs)]:
        save(name+'.csv',data)
    if args.figuras:
        from figuras import dibujar
        dibujar(ROOT,groups,ORDER[:-1],series)
