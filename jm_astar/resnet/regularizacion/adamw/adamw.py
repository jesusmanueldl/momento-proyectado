"""Control de decaimiento. Ejecutar desde 06_ADAMW.cmd en el paquete de Windows."""
import csv
import hashlib
import html
import json
import os
import platform
import statistics as stats
import webbrowser
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SEEDS = (820, 821, 822)
RATES = (.0018, .0036)
WD = .15
LABELS = {lr: f'AdamW · tasa {lr} · WD 0.15' for lr in RATES}


def tabla(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resumir(root, runs, ref):
    if len(runs) != 6 or {(r['lr'], r['semilla']) for r in runs} != {(lr,s) for lr in RATES for s in SEEDS}:
        raise ValueError('Se requieren dos tasas con tres semillas comunes')
    conjunto = {LABELS[lr]: sorted([r for r in runs if r['lr']==lr],key=lambda r:r['semilla'])
                for lr in RATES}
    for name in dict.fromkeys(r['referencia'] for r in ref):
        row = [q for q in ref if q['referencia'] == name]
        if [int(q['semilla']) for q in row] != list(SEEDS):
            raise ValueError('Referencias incompatibles')
        conjunto[name] = row
    pares, medias = [], []
    for lr in RATES:
        label = LABELS[lr]
        for name, registros in conjunto.items():
            if name == label or (lr == RATES[0] and name == LABELS[RATES[1]]):
                continue
            for x, y in zip(conjunto[label], registros):
                pares.append(dict(tasa=lr,semilla=x['semilla'], referencia=name,
                                  delta_pp=x['test_pct']-float(y['test_pct']),
                                  delta_ce=x['test_ce']-float(y['test_ce']),
                                  delta_val_pp=x['val_pct']-float(y['val_pct'])))
    for name, registros in conjunto.items():
        datos = {k: stats.mean(float(r[k]) for r in registros)
                 for k in ('test_pct', 'test_ce', 'val_pct', 'val_ce')}
        medias.append(dict(metodo=name, **datos, de_pp=stats.stdev(float(r['test_pct']) for r in registros)))
    tabla(root/'corridas.csv', [{k:v for k,v in r.items() if k!='hist'} for r in runs])
    tabla(root/'medias.csv', medias)
    tabla(root/'pares.csv', pares)
    tabla(root/'epocas.csv', [dict(tasa=r['lr'], semilla=r['semilla'], **{k:v for k,v in h.items() if k!='decisiones'})
                              for r in runs for h in r['hist']])
    out = """<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Control AdamW</title><style>body{font:16px/1.55 system-ui;color:#133445;margin:4% auto;padding:0 4%;max-width:940px}div{overflow:auto}th,td{padding:10px;text-align:right;border-bottom:1px solid #ddd}th{background:#123647;color:white}td:first-child{text-align:left}table{width:100%;border-collapse:collapse}</style>
<h1>AdamW con decaimiento 0.15</h1><p>ResNet-18 en CIFAR-10 · Tasas máximas 0.0018 y 0.0036 · 30 épocas · Semillas 820, 821 y 822. Las dos primeras filas son nuevas. El resto son referencias históricas. El conjunto de prueba ya se había consultado.</p>
<div><table><tr><th>Método</th><th>Prueba %</th><th>DE (pp)</th><th>CE de prueba</th><th>Validación %</th></tr>"""
    for m in medias:
        out += (f"<tr><td>{html.escape(m['metodo'])}</td><td>{m['test_pct']:.3f}</td>"
                f"<td>{m['de_pp']:.3f}</td><td>{m['test_ce']:.5f}</td><td>{m['val_pct']:.3f}</td></tr>")
    out += """</table></div><h2>Diferencias de exactitud en prueba (pp)</h2>
<p>AdamW nuevo menos referencia. Un valor positivo favorece a AdamW nuevo.</p>
<div><table><tr><th>Tasa de AdamW</th><th>Referencia</th><th>820</th><th>821</th><th>822</th><th>Media</th></tr>"""
    for lr in RATES:
        for m in medias:
            dif = [q['delta_pp'] for q in pares if q['referencia']==m['metodo'] and q['tasa']==lr]
            if not dif:
                continue
            out += f'<tr><td>{lr}</td><td>'+html.escape(m['metodo'])+'</td>'
            out += ''.join(f'<td>{n:+.3f}</td>' for n in dif+[stats.mean(dif)])+'</tr>'
    out += '</table></div><p>La tasa 0.0018 conserva la referencia original y cambia el decaimiento. La tasa 0.0036 viene del barrido previo. Se presentan ambas sin seleccionar por prueba. La comparación es exploratoria.</p></html>'
    (root/'informe.html').write_text(out, encoding='utf8')
    return medias


def main():
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import comparar as c
    torch = c.torch
    if not torch.cuda.is_available() or torch.version.cuda != '12.8' or torch.__version__.split('+')[0]!='2.7.1':
        raise RuntimeError('Hace falta PyTorch 2.7.1 con CUDA 12.8. Ejecuta 01_INSTALAR.cmd.')
    dev = torch.device('cuda:0')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    sources = sorted([*Path('.').glob('*.py'), *Path('jm_astar').glob('*.py'), Path('referencias.csv')])
    cfg = dict(modo='adamw06', equipo=torch.cuda.get_device_name(0), python=platform.python_version(),
               torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               lote=64, tamanos=[45000,5000,10000], semillas=list(SEEDS), tasas=list(RATES), wd=WD, epocas=30,
               codigo=hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest(),
               parametros=sum(p.numel() for p in c.resnet18().parameters()))
    root = Path('resultados') / ('adamw_'+hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12])
    root.mkdir(parents=True, exist_ok=True)
    c.guardar(cfg, root/'config.json')
    print('Control AdamW', cfg['equipo'], root)
    with open('referencias.csv',encoding='utf-8-sig') as f:
        ref = list(csv.DictReader(f))
    with c.sin_suspension():
        data = c.Datos(cfg, dev)
        # Calentamiento excluido del tiempo. Cada corrida reinicializa la red con su semilla.
        torch.manual_seed(71)
        model = c.resnet18().to(dev)
        opt = c.optimizador(model, c.W, RATES[0], WD)
        data.epoca(71, 0)
        x,y = data.lote(0,64)
        c.F.cross_entropy(model(x),y).backward()
        opt.step()
        c.sinc(dev)
        del model,opt,x,y
        runs = []
        for j,seed in enumerate(SEEDS):
            for lr in (RATES if j%2==0 else RATES[::-1]):
                idx = RATES.index(lr)
                r = c.corrida(data, root, cfg, c.W, seed, lr, WD, 30, 'final', idx)
                if (len(r['hist'])!=30 or r['pasos']!=21090 or r['semilla']!=seed or
                        r['wd']!=WD or r['lr']!=lr or r['metodo']!=c.W):
                    raise ValueError('Registro de entrenamiento incompleto o incompatible')
                runs.append(r)
                print(f"Completadas {len(runs)} de 6 corridas.")
    print(resumir(root,runs,ref)[0])
    target = root / 'Resultados_AdamW_06.zip'
    with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
        for file in ['config.json','corridas.csv','medias.csv','pares.csv','epocas.csv','informe.html',
                     *[f'final_{c.METODOS.index(c.W)}_{s}_{i}.json' for s in SEEDS for i in range(len(RATES))]]:
            z.write(root/file,file)
        z.write('referencias.csv')
    target.with_suffix('.tmp').replace(target)
    print('Resultados completos en', target.resolve())
    webbrowser.open((root/'informe.html').resolve().as_uri())


if __name__ == '__main__':
    main()
