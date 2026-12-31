"""Recalcula los controles de WD 0.005 desde los seis registros nuevos y los tres de A*."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZipFile

DIR = Path(__file__).resolve().parent
DATOS = DIR/'datos'
ANTERIOR = DIR.parents[1]/'datos'
ARCHIVO_A = DIR.parent/'repeticion/datos/registros.json.gz'
ARCHIVO_BN = DATOS/'controles.json.gz'
A, B, N = 'JM-ProMo A*', 'JM sin búsqueda', 'Nesterov desacoplado'
METODOS = A, B, N
SEMILLAS = 820, 821, 822


def leer(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def guardar(nombre, filas):
    with (DATOS/nombre).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, list(filas[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(filas)


def verificar(r):
    assert (r['fase'], r['wd'], r['lr'], r['pasos']) == ('final', .005, .06, 21090)
    hist = r['hist']
    assert [h['epoca'] for h in hist] == list(range(1,31))
    assert all(h['pasos']==703 and 0 < h['seg'] < math.inf and h['norma']>0 for h in hist)
    assert math.isclose(sum(h['seg'] for h in hist),r['seg'])
    assert max(h['MiB'] for h in hist)==r['MiB']
    assert all(hist[-1][k]==r[k] for k in ['val_pct','val_ce'])
    assert 0 <= r['test_pct'] <= 100 and 0 <= r['test_ce'] < math.inf
    ds = [d for h in hist for d in h['decisiones']]
    esperados = [k+1 for k in range(0,21090,20) if k%703<702] if r['metodo']==A else []
    assert [d['paso'] for d in ds] == esperados
    return ds


def cotejar(fila, referencia):
    for k, v in fila.items():
        if isinstance(referencia[k], (int,float)):
            assert math.isclose(float(v), referencia[k], rel_tol=1e-11, abs_tol=1e-12), k
        else:
            assert v==referencia[k], k


def contrastes_informe(actuales, originales):
    planes = [(A,A,originales,'A* nuevo − A* original'),
              (A,'Nesterov',originales,'A* nuevo − Nesterov original'),
              (A,'AdamW',originales,'A* nuevo − AdamW original'),
              (A,B,actuales,'A* nuevo − JM nuevo sin búsqueda'),
              (B,N,actuales,'JM nuevo sin búsqueda − Nesterov desacoplado'),
              (N,'Nesterov',originales,'Nesterov desacoplado − Nesterov original')]
    filas = []
    for m,k,ref,nombre in planes:
        for s in SEMILLAS:
            x,y = actuales[m,s],ref[k,s]
            filas.append(dict(comparacion=nombre,semilla=s,prueba_nueva=x['test_pct'],
                              prueba_ref=float(y['test_pct']),delta_pp=x['test_pct']-float(y['test_pct']),
                              delta_ce=x['test_ce']-float(y['test_ce']),
                              delta_val_pp=x['val_pct']-float(y['val_pct'])))
    return filas


def comprobar_zip(path, actuales, originales):
    """Valida el ZIP del laboratorio sin ejecutar código ni extraer archivos."""
    with ZipFile(path) as z, ZipFile(DIR.parent/'JM_ResNet_Regularizacion_GPU.zip') as lab:
        assert z.testzip() is None
        assert z.read('original.csv') == (ANTERIOR/'corridas.csv').read_bytes()
        cfg = json.loads(z.read('config.json'))
        archivos = sorted(p for p in lab.namelist() if p.endswith(('.py','original.csv')))
        firma = hashlib.sha256(b''.join(lab.read(p) for p in archivos)).hexdigest()
        assert cfg['codigo']==firma and cfg['lote']==64 and cfg['tamanos']==[45000,5000,10000]
        assert cfg['parametros']==11173962 and cfg['modo']=='principal'
        for (m,s), r in actuales.items():
            assert json.loads(z.read(f'final_{METODOS.index(m)}_{s}_0.json'))==r
        def tabla(nombre):
            return list(csv.DictReader(io.StringIO(z.read(nombre+'_controles.csv').decode('utf-8-sig'))))
        corr, ep, pp = map(tabla, ['corridas','epocas','pares'])
        assert (len(corr),len(ep),len(pp))==(9,270,18)
        assert {(d['metodo'],int(d['semilla'])) for d in corr} == set(actuales)
        assert len({(d['metodo'],d['semilla'],d['epoca']) for d in ep})==270
        for d in corr:
            r = actuales[d['metodo'],int(d['semilla'])]
            ds = verificar(r)
            poda = 100*(1-sum(q['completed'] for q in ds)/(9*len(ds))) if ds else ''
            cotejar(d,dict(r,norma_final=r['hist'][-1]['norma'],decisiones=len(ds),
                           mediana_epoca_s=median(h['seg'] for h in r['hist']),rutas_omitidas_pct=poda))
        for d in ep:
            r = actuales[d['metodo'],int(d['semilla'])]
            cotejar(d,dict(r,**r['hist'][int(d['epoca'])-1]))
        for fila, calculada in zip(pp, contrastes_informe(actuales, originales)):
            cotejar(fila, calculada)
        print('Verificados el código, los nueve JSON, 270 épocas y 18 comparaciones del ZIP.')


def analizar(archivo=None):
    with (ANTERIOR/'corridas.csv').open(encoding='utf-8-sig') as f:
        prev = {(r['metodo'],int(r['semilla'])):r for r in csv.DictReader(f)}
    runs = leer(ARCHIVO_A)+leer(ARCHIVO_BN)
    actual = {(r['metodo'],r['semilla']):r for r in runs}
    assert len(runs)==9 and set(actual)=={(m,s) for m in METODOS for s in SEMILLAS}
    for r in runs:
        verificar(r)
    if archivo:
        comprobar_zip(archivo,actual,prev)
    resumen, curvas, pares, wd = [], [], [], []
    for m in METODOS:
        rr = [actual[m,s] for s in SEMILLAS]
        def metric(k):
            return [r[k] for r in rr]
        t = [h['seg'] for r in rr for h in r['hist']]
        resumen.append(dict(metodo=m,prueba_pct=mean(metric('test_pct')),de_pp=stdev(metric('test_pct')),
             prueba_ce=mean(metric('test_ce')),validacion_pct=mean(metric('val_pct')),
             validacion_ce=mean(metric('val_ce')),seg_epoca=mean(t),mediana_s=median(t),
             max_MiB=max(metric('MiB')),norma_final=mean(r['hist'][-1]['norma'] for r in rr)))
        for e in range(30):
            hs = [r['hist'][e] for r in rr]
            curvas.append(dict(metodo=m,epoca=e+1,val_pct=mean(h['val_pct'] for h in hs),
                               val_ce=mean(h['val_ce'] for h in hs),norma=mean(h['norma'] for h in hs)))
    for nombre,m,k in [('Búsqueda',A,B),('Proyección',B,N),('Conjunto',A,N)]:
        for s in SEMILLAS:
            x,y = actual[m,s],actual[k,s]
            pares.append(dict(contraste=nombre,primero=m,referencia=k,semilla=s,
                delta_pp=x['test_pct']-y['test_pct'],delta_ce=x['test_ce']-y['test_ce'],
                delta_val_pp=x['val_pct']-y['val_pct'],delta_val_ce=x['val_ce']-y['val_ce'],
                delta_s_epoca=(x['seg']-y['seg'])/30))
    for s in SEMILLAS:
        a0,b0 = [float(prev[m,s]['test_pct']) for m in (A,B)]
        a1,b1 = [actual[m,s]['test_pct'] for m in (A,B)]
        wd.append(dict(semilla=s,con_00005=a0,con_0005=a1,sin_00005=b0,sin_0005=b1,
               mejora_con_pp=a1-a0,mejora_sin_pp=b1-b0,aporte_anterior_pp=a0-b0,
               aporte_actual_pp=a1-b1,cambio_aporte_pp=(a1-b1)-(a0-b0)))
    guardar('contrastes_informe.csv',contrastes_informe(actual,prev))
    guardar('corridas.csv',[{k:v for k,v in r.items() if k!='hist'} for r in runs])
    for k,l in [('resumen',resumen),('validacion',curvas),('pares',pares),('decaimiento',wd)]:
        guardar(k+'.csv',l)
    for r in resumen:
        print(r)
    for j in range(0,9,3):
        rr=pares[j:j+3]
        print(rr[0]['contraste'], 'Δ pp', mean(x['delta_pp'] for x in rr),
              'DE pp', stdev(x['delta_pp'] for x in rr), 'Δ CE',mean(x['delta_ce'] for x in rr),
              'tiempo extra %',100*(sum(actual[x['primero'],x['semilla']]['seg'] for x in rr)/
                                    sum(actual[x['referencia'],x['semilla']]['seg'] for x in rr)-1))
    return resumen, curvas, pares, wd


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Ejecutar sin -O para mantener las verificaciones activas.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',type=Path,help='Copia local de Resultados_WD_controles.zip para cotejo opcional')
    ap.add_argument('--figuras', action='store_true')
    args=ap.parse_args()
    datos=analizar(args.zip)
    if args.figuras:
        if __package__:
            from .figuras import dibujar
        else:
            from figuras import dibujar
        dibujar(DIR,*datos)
