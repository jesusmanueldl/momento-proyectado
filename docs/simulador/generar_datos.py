"""Genera la copia local del control 06 para abrir el simulador sin servidor."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'jm_astar' / 'resnet'
REG = ROOT / 'regularizacion'
DATA = REG / 'adamw' / 'datos'


def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build():
    old = read(ROOT/'datos/corridas.csv')
    jm = read(REG/'controles/datos/corridas.csv')
    adam = read(DATA/'corridas.csv')
    curves = read(DATA/'validacion.csv')
    summary = read(DATA/'resumen.csv')
    methods = {}
    for key, name, rate, wd, records in [
        ('jm','JM-ProMo A*',.06,.005,jm),('off','JM sin búsqueda',.06,.005,jm),
        ('ne','Nesterov desacoplado',.06,.005,jm),('ad','AdamW',.0036,.15,adam),
        ('low','AdamW',.0018,.15,adam),('old','AdamW',.0018,.01,old)]:
        tag = name + (f' · tasa {rate}' if name=='AdamW' else '') + f' · WD {wd}'
        pick = sorted((r for r in records if r['metodo']==name and float(r['lr'])==rate),
                      key=lambda r:int(r['semilla']))
        series = sorted((r for r in curves if r['metodo']==tag),key=lambda r:int(r['epoca']))
        if ([int(r['semilla']) for r in pick]!=[820,821,822]
                or [int(r['epoca']) for r in series]!=list(range(1,31))
                or any(int(r['pasos'])!=21090 or float(r.get('wd',.01))!=wd for r in pick)):
            raise ValueError(tag)
        m, = [r for r in summary if r['metodo']==tag]
        d = dict(name=name, rate=rate, wd=wd)
        for suffix in ('pct','ce'):
            d[suffix] = [float(r['val_'+suffix]) for r in series]
            d['test_'+suffix] = [float(r['test_'+suffix]) for r in pick]
            if not (math.isclose(d[suffix][-1],float(m['val_'+suffix]),abs_tol=1e-12)
                    and math.isclose(mean(d['test_'+suffix]),float(m['test_'+suffix]),abs_tol=1e-12)):
                raise ValueError(tag)
        if key=='old':
            row, = [r for r in read(ROOT/'datos/resumen.csv') if r['metodo']==name]
            d['sec'] = float(row['seg_por_epoca_89'])
        else:
            d['sec'] = mean(float(r['seg']) for r in pick)/30
        methods[key] = d
    return '// Generado con generar_datos.py desde los CSV del repositorio.\nconst GPU = '+json.dumps(
        methods,ensure_ascii=False,allow_nan=False,indent=2)+';\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    path=HERE/'datos.js'
    text=build()
    if parser.parse_args().check:
        if path.read_text(encoding='utf8')!=text:
            raise SystemExit('datos.js difiere de los CSV')
    else:
        path.write_text(text,encoding='utf8')
    print('6 ajustes, 180 medias por época y 18 pruebas finales verificadas.')
