"""Verifica las tres corridas finales y las compara con las referencias históricas."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

BASE = Path(__file__).resolve().parent
DATOS = BASE / 'datos'
ANTES = BASE.parents[1] / 'datos'
SEMILLAS = (820, 821, 822)
JM = 'JM-ProMo A*'
NUEVO = 'JM-ProMo A* 0.005'
REFERENCIAS = (JM, 'Nesterov', 'AdamW')


def leer(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def guardar(nombre, filas):
    with (DATOS/nombre).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(filas[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(filas)


def verificar(r):
    assert (r['metodo'], r['fase'], r['wd'], r['lr']) == (JM, 'final', .005, .06)
    h = r['hist']
    assert [x['epoca'] for x in h] == list(range(1,31))
    assert all(x['pasos']==703 and x['seg']>0 and x['norma']>0 for x in h)
    assert r['pasos']==sum(x['pasos'] for x in h)==21090
    assert math.isclose(r['seg'],sum(x['seg'] for x in h))
    assert r['MiB']==max(x['MiB'] for x in h)
    assert all(r[k]==h[-1][k] for k in ('val_pct','val_ce'))
    assert 0<=r['test_pct']<=100 and math.isfinite(r['test_ce']) and r['test_ce']>=0
    ds = []
    for x in h:
        for d in x['decisiones']:
            assert (d['paso']-1)//703+1 == x['epoca']
            assert 1<=d['expanded']<=3 and d['expanded']<=d['completed']<=3*d['expanded']
            assert math.isfinite(d['cost']) and d['cost']>=0
            for j,k in [('first','a1'),('second','a2')]:
                assert d[j] in range(3) and d[k]==(1,.5,2)[d[j]]
            ds.append(d)
    assert [d['paso'] for d in ds]==[i+1 for i in range(0,21090,20) if i%703<702]
    return ds


def analizar():
    with gzip.open(DATOS/'registros.json.gz','rt',encoding='utf-8') as f:
        runs=json.load(f)
    assert tuple(r['semilla'] for r in runs)==SEMILLAS
    originales=leer(ANTES/'corridas.csv')
    curvas=leer(ANTES/'curvas.csv')
    medidas, busqueda=[], []
    for r in runs:
        ds=verificar(r)
        medidas.append({k:v for k,v in r.items() if k!='hist'})
        busqueda.append(dict(semilla=r['semilla'], decisiones=len(ds),
            rutas=sum(d['completed'] for d in ds), gradientes_2=sum(d['expanded'] for d in ds),
            doble_1=sum(d['a1']==2 for d in ds), doble_2=sum(d['a2']==2 for d in ds)))
        for x in r['hist']:
            curvas.append(dict(metodo=NUEVO,semilla=r['semilla'],**{k:v for k,v in x.items() if k!='decisiones'}))
    guardar('corridas.csv',medidas)
    guardar('busqueda.csv',busqueda)
    resumen, epocas, contrastes=[], [], []
    for m in (NUEVO,*REFERENCIAS):
        rr=runs if m==NUEVO else sorted((r for r in originales if r['metodo']==m),key=lambda r:int(r['semilla']))
        assert tuple(int(r['semilla']) for r in rr)==SEMILLAS
        assert all(int(r['pasos'])==21090 for r in rr)
        def valores(k):
            return [float(a[k]) for a in rr]
        h=[x for x in curvas if x['metodo']==m]
        assert sorted((int(x['semilla']),int(x['epoca'])) for x in h)==[(s,e) for s in SEMILLAS for e in range(1,31)]
        t=[float(x['seg']) for x in h if (int(x['semilla']),int(x['epoca']))!=(822,29)]
        assert len(t)==89
        resumen.append(dict(metodo=m, prueba_pct=mean(valores('test_pct')),de_pp=stdev(valores('test_pct')),
            prueba_ce=mean(valores('test_ce')),validacion_pct=mean(valores('val_pct')),
            validacion_ce=mean(valores('val_ce')),seg_epoca_89=mean(t),pico_MiB=max(valores('MiB'))))
        for e in range(1,31):
            grupo=[x for x in h if int(x['epoca'])==e]
            epocas.append(dict(metodo=m,epoca=e,val_pct=mean(float(x['val_pct']) for x in grupo),
                               val_ce=mean(float(x['val_ce']) for x in grupo)))
        if m==NUEVO:
            continue
        pp=[r['test_pct']-y for r,y in zip(runs,valores('test_pct'))]
        contrastes.append(dict(referencia=m,**{f'pp_{s}':x for s,x in zip(SEMILLAS,pp)},
            media_pp=mean(pp), victorias=sum(x>0 for x in pp),
            delta_ce=resumen[0]['prueba_ce']-resumen[-1]['prueba_ce'],
            delta_validacion_pp=resumen[0]['validacion_pct']-resumen[-1]['validacion_pct'],
            tiempo_extra_pct=100*(resumen[0]['seg_epoca_89']/mean(t)-1)))
    guardar('resumen.csv',resumen)
    guardar('contrastes.csv',contrastes)
    guardar('validacion.csv',epocas)
    n=sum(b['decisiones'] for b in busqueda)
    for k,m in [('rutas',9),('gradientes_2',3)]:
        ejecutado=sum(b[k] for b in busqueda)
        print(k,ejecutado,'de',m*n,'omitido %',100*(1-ejecutado/(n*m)))
    for name in ['resumen.csv','contrastes.csv','busqueda.csv']:
        print((DATOS/name).read_text(encoding='utf-8'))
    return resumen,epocas,contrastes


if __name__=='__main__':
    resultados=analizar()
    if '--figuras' in sys.argv:
        if __package__:
            from .figuras import dibujar
        else:
            from figuras import dibujar
        dibujar(BASE,*resultados)
