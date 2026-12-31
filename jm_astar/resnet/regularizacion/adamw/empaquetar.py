"""Construye el control aislado reutilizando el programa publicado en 02–05."""
import csv
import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
WD = HERE.parent
CMD = r"""@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
set "EXE=.venv\Scripts\python.exe"
if not exist "%EXE%" set "EXE=..\JM_WD_GPU\.venv\Scripts\python.exe"
if not exist "%EXE%" set "EXE=..\JM_ResNet_GPU\.venv\Scripts\python.exe"
if not exist "%EXE%" (
    echo Falta el entorno. Ejecuta 01_INSTALAR.cmd en esta carpeta.
    pause
    exit /b 1
)
"%EXE%" -u adamw.py
if errorlevel 1 (
    echo Se interrumpio el control. Revisa el mensaje anterior y LEEME.txt.
    pause
    exit /b 1
)
pause
"""
LEEME = """Control 06. Solo AdamW con decaimiento 0.15 en ResNet-18.
Extrae la carpeta JM_AdamW_06 junto a JM_WD_GPU o JM_ResNet_GPU.
Ejecuta 06_ADAMW.cmd. Busca el entorno de Python local o el de esos laboratorios.
Si falta, 01_INSTALAR.cmd instala el entorno local. Se requiere Python de 64 bits
3.10 a 3.12, la GPU NVIDIA y el controlador compatible con CUDA 12.8.
Reutiliza CIFAR-10 binario si se encuentra en datos de un laboratorio hermano.
Si falta, intenta descargarlo. La ruta manual dentro de esta carpeta es
datos/cifar-10-binary.tar.gz desde https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz

Tasas 0.0018 y 0.0036. WD 0.15. Seis corridas de 30 épocas, semillas 820, 821 y 822.
Tiempo orientativo de entrenamiento en la RTX 4060 Ti de referencia, 126 minutos
más preparación, validaciones y guardado. No cambies de equipo durante la prueba.
Si se interrumpe, vuelve a ejecutar el mismo CMD en la misma carpeta.
Retoma la última época guardada. No uses puntos de control .pt de terceros.
No ejecutes dos instancias al mismo tiempo. La carpeta de salida es independiente.
El informe local se abrirá al final. Comparte solo Resultados_AdamW_06.zip en
resultados/adamw_.../ para revisar el resultado. Los pesos no están en el ZIP.
Se incluyen funciones del laboratorio anterior para conservar la implementación.
El único acceso previsto al experimento es 06_ADAMW.cmd.
"""


def referencias():
    data = io.StringIO()
    campos = ['referencia','semilla','test_pct','test_ce','val_pct','val_ce']
    w = csv.DictWriter(data,campos,lineterminator='\n')
    w.writeheader()
    for path, labels in [
        (WD.parent/'datos/corridas.csv',{'AdamW':'AdamW · tasa 0.0018 · WD 0.01','Nesterov':'Nesterov · L2 0.0005'}),
        (WD/'controles/datos/corridas.csv',{'JM-ProMo A*':'JM-ProMo A* · WD 0.005',
            'JM sin búsqueda':'JM sin búsqueda · WD 0.005','Nesterov desacoplado':'Nesterov desacoplado · WD 0.005'})]:
        with path.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        for metodo, etiqueta in labels.items():
            sub = sorted((r for r in rows if r['metodo']==metodo),key=lambda r:int(r['semilla']))
            assert [int(r['semilla']) for r in sub]==[820,821,822]
            for r in sub:
                w.writerow(dict(referencia=etiqueta,**{k:r[k] for k in campos[1:]}))
    return data.getvalue()


def construir():
    with ZipFile(WD/'JM_ResNet_Regularizacion_GPU.zip') as old, ZipFile(HERE/'JM_AdamW_06.zip','w') as out:
        def add(name, body):
            if isinstance(body,str):
                if name.endswith(('.cmd','.txt')):
                    body = body.replace('\r\n','\n').replace('\n','\r\n')
                body = body.encode('utf8')
            out.writestr(ZipInfo('JM_AdamW_06/'+name),body,compress_type=ZIP_DEFLATED)
        for name in old.namelist():
            short = name.split('/',1)[1]
            if short in ('LICENSE','NOTICE','01_INSTALAR.cmd','comparar.py','reporte.py','red.py') or short.startswith('jm_astar/'):
                add(short,old.read(name))
            elif short=='instalar.py':
                add(short,old.read(name).replace(b'02_REPETIR_JM.cmd',b'06_ADAMW.cmd'))
            elif short=='datos.py':
                txt = old.read(name).decode('utf8')
                mark = '    if not p.exists() and previo.is_file() and correcto(previo):'
                assert mark in txt
                txt = txt.replace(mark,"    if not previo.is_file():\n        previo = Path('..')/'JM_WD_GPU'/'datos'/ARCHIVO\n"+mark)
                add(short,txt)
        add('adamw.py',(HERE/'adamw.py').read_bytes())
        add('referencias.csv',referencias())
        add('06_ADAMW.cmd',CMD)
        add('LEEME.txt',LEEME)
    print('JM_AdamW_06.zip generado.')


if __name__ == '__main__':
    construir()
