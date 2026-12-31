"""Pruebas sin CUDA del paquete, el calendario y el informe con la referencia anterior."""
import ast
import csv
import io
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

from adamw import SEEDS, RATES, WD, resumir
from empaquetar import HERE, referencias


def calendario(texto):
    # Solo se extrae la función del programa local del repositorio.
    mod = ast.parse(texto)
    fn, = [node for node in mod.body if isinstance(node, ast.FunctionDef) and node.name == 'tasa']
    env = dict(math=math)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'calendario', 'exec'), env)
    return env['tasa']


def verificar():
    with ZipFile(HERE/'JM_AdamW_06.zip') as pack, ZipFile(HERE.parent/'JM_ResNet_Regularizacion_GPU.zip') as old:
        assert pack.testzip() is None
        for p in pack.namelist():
            if p.endswith('.py'):
                compile(pack.read(p),p,'exec')
        for f in ['comparar.py','red.py']:
            assert pack.read('JM_AdamW_06/'+f) == old.read('JM_WD_GPU/'+f)
        assert pack.read('JM_AdamW_06/adamw.py') == (HERE/'adamw.py').read_bytes()
        assert pack.read('JM_AdamW_06/referencias.csv').decode('utf8') == referencias()
        assert b' -u adamw.py' in pack.read('JM_AdamW_06/06_ADAMW.cmd')
        tasa = calendario(pack.read('JM_AdamW_06/comparar.py'))
    with ZipFile(HERE.parents[1]/'laboratorio.zip') as z:
        previa = calendario(z.read('JM_ResNet_GPU/entrenar.py'))
    LR = RATES[0]
    assert WD == .15 and RATES == (.0018,.0036)
    n = 21090
    for i in range(n):
        assert math.isclose(tasa(LR,i,n),previa(LR,i,n),rel_tol=1e-13)
        assert math.isclose(tasa(RATES[1],i,n),previa(RATES[1],i,n),rel_tol=1e-13)
        assert math.isclose(tasa(LR,i,n)/6,tasa(.06,i,n)*.005,rel_tol=1e-13)
    for lr,wd in [(LR,.01),(LR,.15),(LR,1/6),(LR,.17),(.0036,.15),(.0036,1/12)]:
        r = math.prod(1-tasa(lr,i,n)*wd for i in range(n))
        print(lr,wd,'retención %',100*r)
    # El informe se prueba con la referencia histórica contra sí misma y se descarta.
    ref = list(csv.DictReader(io.StringIO(referencias())))
    with (HERE.parents[1]/'datos/curvas.csv').open(encoding='utf-8-sig') as f:
        curvas = [x for x in csv.DictReader(f) if x['metodo']=='AdamW']
    assert len(curvas)==90
    runs = [dict(lr=lr,semilla=s,hist=[{k:v for k,v in h.items() if k!='semilla'}
                                for h in curvas if int(h['semilla'])==s],**{k:float(r[k]) for k in ('val_pct','val_ce','test_pct','test_ce')})
            for lr in RATES for s,r in zip(SEEDS,ref[:3])]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        medias = resumir(root,runs,ref)
        assert len(medias)==7 and medias[0]['test_pct']==medias[1]['test_pct']==medias[2]['test_pct']
        with (root/'pares.csv').open(encoding='utf-8-sig') as f:
            pares = list(csv.DictReader(f))
        assert len(pares)==33 and all(float(x['delta_pp'])==0 for x in pares[:3])
        with (root/'epocas.csv').open(encoding='utf-8-sig') as f:
            assert len(list(csv.DictReader(f)))==180
    print('Calendario, estructura y cálculo del informe verificados.')


if __name__=='__main__':
    verificar()
