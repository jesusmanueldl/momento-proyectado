"""Reanaliza el estudio GPU. La exclusión temporal es específica de este conjunto."""
from collections import Counter
import csv
import gzip
import math
import sys
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from .series import derivar
else:
    from series import derivar

BASE = Path(__file__).resolve().parent
DIR = BASE/'datos'
METODOS = ['AdamW','Nesterov','JM sin búsqueda','JM-ProMo A*']
SEMILLAS = (820,821,822)
SUSPENSION = (822,29)
PARES = {(s,e) for s in SEMILLAS for e in range(1,31)}
LIBRES = PARES-{SUSPENSION}


def leer(nombre):
    abrir = gzip.open if nombre.endswith('.gz') else open
    with abrir(DIR/nombre, 'rt', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def escribir(nombre, filas):
    with (DIR/nombre).open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,list(filas[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(filas)


def resumen():
    corridas, curvas, ajustes, dec = map(leer,['corridas.csv','curvas.csv','ajuste.csv','decisiones.csv.gz'])
    assert len(corridas)==12 and len(curvas)==360 and len(ajustes)==12
    filas, comparaciones = [], []
    tiempos, pruebas = {}, {}
    for m in METODOS:
        aj = [a for a in ajustes if a['metodo']==m]
        assert len(aj)==3 and all(int(a['pasos'])==3515 and int(a['semilla'])==810 for a in aj)
        lr = float(min(aj,key=lambda r:float(r['val_ce']))['lr'])
        assert lr==max(float(a['lr']) for a in aj)
        r = {int(a['semilla']):a for a in corridas if a['metodo']==m}
        h = {(int(a['semilla']),int(a['epoca'])):a for a in curvas if a['metodo']==m}
        assert set(r)==set(SEMILLAS) and set(h)==PARES
        t = {p:float(h[p]['seg']) for p in h}
        assert all(int(a['pasos'])==703 and float(a['seg'])>0 for a in h.values())
        for s,a in r.items():
            assert int(a['pasos'])==21090 and float(a['lr'])==lr
            assert math.isclose(float(a['seg']),sum(t[s,e] for e in range(1,31)))
            assert all(a[k]==h[s,30][k] for k in ['val_pct','val_ce'])
        tiempos[m]=t
        pruebas[m]=[float(r[s]['test_pct']) for s in SEMILLAS]
        segundos=mean(t[p] for p in LIBRES)
        filas.append(dict(metodo=m,lr=lr,exactitud_pct=mean(pruebas[m]),de_pp=stdev(pruebas[m]),
                          ce=mean(float(a['test_ce']) for a in r.values()),
                          seg_por_epoca_89=segundos,imagenes_por_s=703*64/segundos,
                          seg_brutos_por_corrida=mean(float(a['seg']) for a in r.values()),
                          max_MiB=max(float(a['MiB']) for a in r.values())))
    assert [(m,p) for m,t in tiempos.items() for p,v in t.items() if v>1000]==[(METODOS[-1],SUSPENSION)]
    for i,m in enumerate(METODOS[:-1]):
        delta=[x-y for x,y in zip(pruebas[METODOS[-1]],pruebas[m])]
        comparaciones.append(dict(referencia=m,**{f'pp_{s}':v for s,v in zip(SEMILLAS,delta)},
            pp_media=mean(delta),victorias=sum(d>0 for d in delta),
            delta_ce=filas[-1]['ce']-filas[i]['ce'],
            sobrecoste_pct=100*(filas[-1]['seg_por_epoca_89']/filas[i]['seg_por_epoca_89']-1)))
    esperados={i+1 for i in range(0,21090,20) if i%703<702}
    for s in SEMILLAS:
        grupo=[a for a in dec if int(a['semilla'])==s]
        assert len(grupo)==len(esperados) and {int(a['paso']) for a in grupo}==esperados
    assert len(dec)==3*len(esperados)
    for a in dec:
        assert (int(a['paso'])-1)//703+1==int(a['epoca'])
        assert 1<=int(a['expanded'])<=3 and int(a['expanded'])<=int(a['completed'])<=3*int(a['expanded'])
        assert math.isfinite(float(a['cost'])) and float(a['cost'])>=0
        for key,j in [('first','a1'),('second','a2')]:
            assert int(a[key]) in (0,1,2) and (1,.5,2)[int(a[key])]==float(a[j])
    epocas,bloques = derivar(curvas,dec,METODOS,SEMILLAS,filas[-1]['lr'],21090)
    escribir('validacion.csv',epocas)
    escribir('bloques.csv',bloques)
    frecuencias=[]
    for clave,n in [('expanded',3),('completed',9)]:
        cuenta=Counter(int(a[clave]) for a in dec)
        for k in range(1,n+1):
            frecuencias.append(dict(metrica=clave,cantidad=k,decisiones=cuenta[k],
                                    porcentaje=100*cuenta[k]/len(dec)))
    escribir('frecuencias.csv',frecuencias)
    escribir('resumen.csv',filas)
    escribir('contrastes.csv',comparaciones)
    for key,n in [('expanded',3),('completed',9)]:
        real=sum(int(a[key]) for a in dec)
        print(key,real,'/',n*len(dec),'omitido %',100*(1-real/(n*len(dec))))
    for j in ['a1','a2']:
        print(j,{f:sum(float(a[j])==f for a in dec) for f in (1,.5,2)})
    print('Época con suspensión (s)',tiempos[METODOS[-1]][SUSPENSION])
    print((DIR/'resumen.csv').read_text(encoding='utf-8'))
    print((DIR/'contrastes.csv').read_text(encoding='utf-8'))
    return pruebas,filas,epocas,bloques,comparaciones,tiempos,frecuencias


if __name__=='__main__':
    resultados=resumen()
    if '--grafica' in sys.argv:
        if __package__:
            from .figuras import generar
        else:
            from figuras import generar
        generar(BASE, METODOS, SEMILLAS, LIBRES, *resultados)
