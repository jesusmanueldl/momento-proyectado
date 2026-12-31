"""Reanaliza el estudio GPU. La exclusión temporal es específica de este conjunto."""
import csv
import gzip
import math
import sys
from pathlib import Path
from statistics import mean, stdev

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
    tiempos, pruebas, validacion = {}, {}, {}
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
        validacion[m]=[mean(float(h[s,e]['val_pct']) for s in SEMILLAS) for e in range(1,31)]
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
    return pruebas,validacion,filas


def grafica(pruebas,validacion,filas):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#183342','axes.labelcolor':'#405a68',
                         'xtick.color':'#415b6b','ytick.color':'#415b6b','axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig=plt.figure(figsize=(12,7.3),facecolor='#f5f8fa')
    fig.text(.055,.925,'JM-ProMo A* en CIFAR-10',fontsize=22,weight='bold')
    fig.text(.055,.874,'ResNet-18 con GroupNorm   /   RTX 4060 Ti   /   30 épocas   /   3 semillas emparejadas',fontsize=12)
    colores=['#275cb3','#af541b','#7651a6','#00836e']
    ax=fig.add_axes([.055,.225,.426,.51])
    bx=fig.add_axes([.648,.225,.297,.51])
    for panel in (ax,bx):
        panel.set_facecolor('#f5f8fa')
        panel.tick_params(length=0,pad=7)
    ax.grid(axis='y',color='#d8e1ea')
    ax.set_title('Exactitud media en validación (%)',loc='left',pad=15,weight='bold')
    for m,c in zip(METODOS,colores):
        ax.plot(range(1,31),validacion[m],color=c,label=m,lw=2)
    ax.set_xticks([1,5,10,15,20,25,30])
    ax.set_xlim(1,30.3)
    ax.set_xlabel('Época')
    ax.legend(frameon=False,fontsize=10,loc='lower right')
    bx.set_title('Exactitud final en prueba (%)',loc='left',weight='bold',pad=15)
    bx.set_xlim(89.95,92.98)
    bx.set_ylim(-.6,3.6)
    bx.set_xticks([90,90.5,91,91.5,92,92.5])
    bx.set_yticks(range(4),[METODOS[i] for i in [0,2,3,1]])
    bx.grid(axis='x',color='#d8e1ea')
    for y,i in enumerate([0,2,3,1]):
        m=METODOS[i]
        bx.scatter(pruebas[m],[y-.12,y,y+.12],s=50,color=colores[i],alpha=.53,zorder=3)
        bx.scatter([filas[i]['exactitud_pct']],[y],marker='D',s=85,color=colores[i],edgecolors='white',zorder=4)
        bx.text(92.94,y,f"{filas[i]['exactitud_pct']:.3f}",ha='right',va='center',weight='bold',color=colores[i])
    bx.set_xlabel('Círculo por semilla · rombo para la media')
    fig.text(.055,.097,'Nesterov lideró las tres semillas. La búsqueda añadió 0.040 puntos en promedio frente al mismo método sin búsqueda.',fontsize=11,weight='bold')
    fig.text(.055,.05,'La suspensión afectó al cronómetro. Todas las corridas se incluyen en las dos gráficas.',fontsize=10,color='#536574')
    fig.savefig(BASE/'comparacion.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    resultados=resumen()
    if '--grafica' in sys.argv:
        grafica(*resultados)
