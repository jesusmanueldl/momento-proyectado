"""Audita los archivos de los pasos 04 y 05. No ejecuta código de los ZIP."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from inferencia import verificar_historial, clasificar

BASE = Path(__file__).resolve().parent
DATOS = BASE / 'datos'
A, B = 'JM-ProMo A*', 'JM sin búsqueda'
L, N, W = 'Nesterov', 'Nesterov desacoplado', 'AdamW'
GRID = {
    W: ((.0006, .0018, .0036), (.01, .05, .15)),
    L: ((.02, .06, .12), (.0001, .0005, .001)),
    B: ((.02, .06, .12), (.0005, .005, .01)),
    A: ((.02, .06, .12), (.0005, .005, .01)),
}


def leer(z, stem, modo):
    raw = z.read(f'{stem}_{modo}.csv').decode('utf-8-sig')
    return [{k: (float(v) if k not in ('fase', 'metodo') and v else v)
             for k, v in r.items()} for r in csv.DictReader(io.StringIO(raw))]


def guardar(nombre, filas):
    with (DATOS / nombre).open('w', encoding='utf8', newline='') as out:
        w = csv.DictWriter(out, list(filas[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(filas)


def comprobar(z, modo, tamanos):
    assert z.testzip() is None
    cfg = json.loads(z.read('config.json'))
    with ZipFile(BASE.parent / 'JM_ResNet_Regularizacion_GPU.zip') as lab:
        files = sorted(p for p in lab.namelist() if p.endswith(('.py', 'original.csv')))
        firma = hashlib.sha256(b''.join(lab.read(p) for p in files)).hexdigest()
    assert cfg['codigo'] == firma and cfg['modo'] == modo
    assert cfg['tamanos'] == tamanos and cfg['lote'] == 64 and cfg['parametros'] == 11173962
    corridas = leer(z, 'corridas', modo)
    epocas = leer(z, 'epocas', modo)
    for r in corridas + epocas:
        assert all(math.isfinite(n) for n in r.values() if isinstance(n, float))
        assert r['seg'] > 0 and r['MiB'] > 0 and r['val_ce'] >= 0
        n = r['val_pct'] * tamanos[1] / 100
        assert 0 <= n <= tamanos[1] and math.isclose(n, round(n))
    return corridas, epocas


def diagnostico():
    with ZipFile(DATOS / 'Resultados_WD_diagnostico.zip') as z:
        corr, ep = comprobar(z, 'diagnostico', [256, 16, 16])
        assert len(corr) == len(ep) == 3
        for i, metodo in enumerate((A, B, N)):
            r = json.loads(z.read(f'diagnostico_{i}_91_0.json'))
            assert r['fase'] == 'diagnostico' and r['semilla'] == 91 and r['metodo'] == metodo
            assert r['lr'] == .001 and r['wd'] == .005 and len(r['hist']) == 1
            h = r['hist'][0]
            assert h['epoca'] == 1 and h['pasos'] == r['pasos'] == 2
            assert all(h[k] == r[k] for k in ('val_ce', 'val_pct', 'seg', 'MiB'))
            assert r['val_pct'] == 12.5 and r['test_pct'] == 6.25 and r['test_ce'] > 0
            ds = h['decisiones']
            if metodo == A:
                assert len(ds) == 1
                d = ds[0]
                assert (d['paso'], d['first'], d['second']) == (1, 1, 1)
                assert (d['a1'], d['a2'], d['expanded'], d['completed']) == (.5, .5, 3, 9)
                assert math.isfinite(d['cost']) and clasificar(3, 9, 1)
            else:
                assert not ds
            resumen = dict(r, norma_final=h['norma'], mediana_epoca_s=h['seg'],
                           decisiones=len(ds), rutas_omitidas_pct=0 if ds else '')
            assert all(resumen[k] == v for k, v in corr[i].items())
            assert all({**r, **h}[k] == v for k, v in ep[i].items())
    print('05 · Tres JSON y dos tablas coherentes. Una búsqueda con 9/9 rutas.')
    guardar('diagnostico.csv', corr)


def clave(r):
    return r['metodo'], r['lr'], r['wd']


def barrido():
    with ZipFile(DATOS / 'Resultados_WD_barrido.zip') as z:
        corr, ep = comprobar(z, 'barrido', [45000, 5000, 10000])
        seleccion = leer(z, 'seleccion', 'barrido')
    D = {clave(r): r for r in corr}
    assert len(D) == len(corr) == 36 and len(ep) == 180
    assert set(D) == {(m, l, d) for m in GRID for l, d in itertools.product(*GRID[m])}
    assert all(r['semilla'] == 810 and 'test_pct' not in r and 'test_ce' not in r for r in corr + ep)
    E = {}
    omitidas = decisiones = 0
    for k, r in D.items():
        hs = E[k] = [h for h in ep if clave(h) == k]
        assert [h['epoca'] for h in hs] == [1, 2, 3, 4, 5]
        assert all(h['pasos'] == 703 for h in hs)
        assert r['fase'] == 'ajuste' and r['pasos'] == 3515
        assert all(hs[-1][q] == r[q] for q in ('val_pct', 'val_ce'))
        assert hs[-1]['norma'] == r['norma_final'] and max(h['MiB'] for h in hs) == r['MiB']
        assert math.isclose(r['seg'], sum(h['seg'] for h in hs))
        assert median(h['seg'] for h in hs) == r['mediana_epoca_s']
        if k[0] == A:
            assert r['decisiones'] == sum(i % 703 < 702 for i in range(0, 3515, 20))
            n = r['rutas_omitidas_pct'] * .01 * 9 * r['decisiones']
            assert math.isclose(n, round(n)) and 0 <= n <= 8*r['decisiones']
            omitidas += round(n)
            decisiones += int(r['decisiones'])
        else:
            assert r['decisiones'] == 0 and r['rutas_omitidas_pct'] == ''
    assert seleccion == [min((r for r in corr if r['metodo'] == m), key=lambda r: r['val_ce'])
                         for m in GRID]
    for r in seleccion:
        assert r['val_pct'] == max(x['val_pct'] for x in corr if x['metodo'] == r['metodo'])
    pares, evolucion = [], []
    for i in range(5):
        comparaciones = []
        for l, d in itertools.product(*GRID[A]):
            a, b = E[A, l, d][i], E[B, l, d][i]
            comparaciones.append(dict(epoca=i+1, lr=l, wd=d, con_pct=a['val_pct'],
                                      sin_pct=b['val_pct'], delta_pp=a['val_pct']-b['val_pct'],
                                      con_ce=a['val_ce'], sin_ce=b['val_ce'],
                                      delta_ce=a['val_ce']-b['val_ce']))
        pares.extend(comparaciones)
        resultados = [E[clave(r)][i] for r in seleccion]
        lider = max((h for h in ep if h['epoca'] == i+1), key=lambda h: h['val_pct'])
        ev = dict(epoca=i+1, lider_36=lider['metodo'], lr=lider['lr'], wd=lider['wd'],
                  max_pct=lider['val_pct'], delta_medio_pp=mean(r['delta_pp'] for r in comparaciones),
                  delta_medio_ce=mean(r['delta_ce'] for r in comparaciones),
                  gana_pct=sum(r['delta_pp'] > 0 for r in comparaciones),
                  gana_ce=sum(r['delta_ce'] < 0 for r in comparaciones))
        ev.update({h['metodo']: h['val_pct'] for h in resultados})
        evolucion.append(ev)
    guardar('corridas.csv', corr)
    guardar('seleccion.csv', seleccion)
    guardar('pares.csv', pares)
    guardar('evolucion.csv', evolucion)
    tiempo = {m: sum(r['seg'] for r in corr if r['metodo'] == m) for m in GRID}
    print('04 · 36 corridas y 180 épocas.', sum(tiempo.values()), 's de entrenamiento.')
    print('Decisiones', decisiones, 'rutas omitidas', omitidas, 'de', decisiones*9)
    print('Tiempo extra %', 100*(tiempo[A]/tiempo[B]-1), 'media final', evolucion[-1])
    return D, evolucion


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Ejecutar sin -O para mantener las verificaciones.')
    parser = argparse.ArgumentParser()
    parser.add_argument('--figuras', action='store_true')
    args = parser.parse_args()
    D, evolucion = barrido()
    diagnostico()
    registro = verificar_historial()
    guardar('segundo_paso.csv', registro)
    if args.figuras:
        from figuras import graficar
        graficar(D, evolucion, registro, BASE)
