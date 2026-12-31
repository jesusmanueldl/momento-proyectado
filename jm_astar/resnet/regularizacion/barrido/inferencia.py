"""Qué permite inferir el registro del buscador con tres factores y dos pasos."""
import csv
import gzip
import itertools
import json
import sys
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
RESNET = BASE.parents[1]
JM = RESNET.parent


def clasificar(ramas, rutas, segundo):
    """True si L2 > L1, False si L2 <= L1, None si el registro no basta.

    Requiere el orden y la poda de plan.py, y que L2 > L1 implique
    L1 + L2 > 2*L1 en la aritmética usada (p. ej. FP32 sumados en FP64).
    """
    assert 1 <= ramas <= 3 and 0 <= segundo < 3
    ultima = rutas - 3*(ramas-1)
    assert 1 <= ultima <= 3
    if ultima < 3:
        assert segundo == ultima-1
        return False
    return True if segundo < 2 else None


def leer(p):
    with gzip.open(p, 'rt', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def validar_digits():
    def llave(r):
        return tuple(r[k] for k in ('task', 'fold', 'seed', 'step'))
    rutas = leer(JM / 'datos/rutas.csv.gz')
    tabla = leer(JM / 'revision/datos/coste.csv.gz')
    datos = {llave(r): r for r in rutas}
    assert len(datos) == len(rutas) == len(tabla) == len(set(map(llave, tabla))) == 600
    subidas = 0
    for d in tabla:
        r = datos[llave(d)]
        i, j = d['first'], d['second']
        assert (i, j, d['routes']) == (r['first'], r['second'], r['complete'])
        pred = clasificar(int(r['expanded']), int(r['complete']), int(j))
        real = float(d[f'l2_{i}_{j}']) > float(d[f'l1_{i}'])
        assert pred is real
        subidas += real
    print('Digits · 600/600 coinciden con las pérdidas guardadas.', subidas, 'subidas.')


def verificar_historial():
    # Ambos laboratorios deben usar la misma lógica que el código auditable del repositorio.
    for archivo in (RESNET / 'laboratorio.zip', BASE.parent / 'JM_ResNet_Regularizacion_GPU.zip'):
        with ZipFile(archivo) as z:
            for nombre in ('plan.py', 'torch_opt.py'):
                p, = [p for p in z.namelist() if p.endswith('/jm_astar/'+nombre)]
                assert z.read(p) == (JM / nombre).read_bytes()
    validar_digits()
    original = leer(RESNET / 'datos/decisiones.csv.gz')
    with gzip.open(BASE.parent / 'repeticion/datos/registros.json.gz', 'rt') as f:
        nuevos = [dict(q, semilla=r['semilla'], epoca=h['epoca']) for r in json.load(f)
                  for h in r['hist'] for q in h['decisiones']]
    salida = []
    for wd, datos in ((.0005, original), (.005, nuevos)):
        assert len(datos) == 3159
        for semilla in (820, 821, 822):
            ds = [r for r in datos if int(r['semilla']) == semilla]
            assert [int(r['paso']) for r in ds] == [i+1 for i in range(0, 21090, 20) if i % 703 < 702]
            for r in ds:
                j = int(r['second'])
                assert float(r['a2']) == (1., .5, 2.)[j]
                r['sube'] = clasificar(int(r['expanded']), int(r['completed']), j)
            for inicio in range(1, 31, 5):
                grupo = [r for r in ds if inicio <= int(r['epoca']) < inicio+5]
                salida.append(dict(wd=wd, semilla=semilla, desde=inicio, hasta=inicio+4,
                                   decisiones=len(grupo), sube=sum(r['sube'] is True for r in grupo),
                                   no_sube=sum(r['sube'] is False for r in grupo),
                                   indeterminado=sum(r['sube'] is None for r in grupo),
                                   nueve_rutas=sum(int(r['completed']) == 9 for r in grupo)))
        assert all('sube' in r and r['sube'] is not None for r in datos)
        print('WD', wd, 'subidas inferidas', sum(r['sube'] for r in datos), 'de', len(datos))
    return salida


def probar_buscador():
    """Prueba exhaustiva en tablas binarias de pérdidas usando el buscador real."""
    sys.path.insert(0, str(JM.parent))
    from jm_astar.plan import buscar, FACTORES
    assert FACTORES == (1., .5, 2.)
    # Con tasas 10 y 1 y dirección -1, cada posición etiqueta una rama o una hoja.
    puntos = [10*a for a in FACTORES] + [10*a+b for a in FACTORES for b in FACTORES]
    assert len(set(puntos)) == 12
    for valores in itertools.product((0., 1.), repeat=12):
        tabla = dict(zip(puntos, valores))
        d = buscar(0., 0., -1., lambda g, v: (g, v), lambda q: -1., tabla.get, 10., 1., 0.)
        pred = clasificar(d.ramas, d.rutas, d.j)
        real = tabla[d.pesos] > tabla[10*FACTORES[d.i]]
        assert pred is None or pred is real
    print('4,096 asignaciones binarias de pérdidas comprobadas con plan.buscar.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Ejecutar sin -O.')
    probar_buscador()
    verificar_historial()
