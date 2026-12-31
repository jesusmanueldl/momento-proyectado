"""Figuras de los controles. Ejecutar analizar.py --figuras."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from statistics import mean

TINTA,GRIS,LINEA = '#123246','#455f71','#dce6eb'
VERDE,MORADO,NARANJA = '#007669','#7545a1','#b24c12'
COLORES=[VERDE,MORADO,NARANJA]
TRAZOS=['-',(0,(6,2)),(0,(2,1.5))]


def crear(titulo,nota):
    f=plt.figure(figsize=(12,5.8))
    f.text(.045,.922,'JM-PROMO A*    /    CONTROLES    /    RESNET-18 EN CIFAR-10',size=11,color=VERDE,weight='bold')
    f.text(.045,.831,titulo,size=20,weight='bold')
    f.text(.045,.763,nota,size=11.7,color=GRIS)
    return f


def cerrar(f,path,nota):
    f.text(.045,.048,nota,size=10.6,color=GRIS)
    f.savefig(path,dpi=144,pil_kwargs={'compress_level':8})
    plt.close(f)


def dibujar(base,resumen,curvas,pares,wd):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':TINTA,
        'axes.labelcolor':GRIS,'axes.titlecolor':TINTA,'xtick.color':GRIS,'ytick.color':GRIS,
        'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':7,
        **{f'axes.spines.{lado}':False for lado in ['left','right','top','bottom']}})
    f=crear('La exactitud mejoró con y sin búsqueda A*',
            'Prueba final  ·  30 épocas por corrida  ·  Semillas 820, 821 y 822 sobre las mismas 10,000 imágenes')
    f.text(.046,.636,'Cambio al aumentar el decaimiento',weight='bold',size=13)
    f.text(.562,.636,'Efecto de activar A* con WD 0.005',weight='bold',size=13)
    a=f.add_axes([.074,.238,.368,.286])
    a.set(xlim=(89.9,92.66),ylim=(-.6,1.6),xticks=[90,90.5,91,91.5,92,92.5],yticks=[])
    a.grid(axis='x',color=LINEA)
    a.set_xlabel('Exactitud media de prueba (%)',labelpad=10)
    for j,(k,col,nom) in enumerate([('con',VERDE,'JM con A*'),('sin',MORADO,'JM sin búsqueda')]):
        yy=1-j
        x1,x2=[mean(r[k+'_'+d] for r in wd) for d in ('00005','0005')]
        a.plot([x1,x2],[yy,yy],lw=2.4,color=col,zorder=2)
        a.scatter(x1,yy,s=82,marker='o',facecolors='white',edgecolors=col,lw=2.4,zorder=4)
        a.scatter(x2,yy,s=88,marker='o',color=col,zorder=4)
        a.text((x1+x2)/2,yy+.205,nom,ha='center',color=col,weight='bold',size=11.4)
        for x in (x1,x2):
            a.text(x,yy-.35,f'{x:.3f}',ha='center',size=11,color=GRIS)
        a.text(92.54,yy,f'{x2-x1:+.2f}',size=11,color=col,weight='bold',va='center')
    h=[Line2D([],[],marker='o',ls='',color=TINTA,ms=7,mfc=fill) for fill in ('white',TINTA)]
    f.legend(h,['WD 0.0005','WD 0.005'],frameon=False,ncol=2,loc='center',bbox_to_anchor=(.24,.569),
             handletextpad=.25,fontsize=10.8)
    f.add_artist(Line2D([.51,.51],[.175,.676],transform=f.transFigure,color=LINEA))
    b=f.add_axes([.607,.231,.341,.326])
    delta=[x['delta_pp'] for x in pares if x['contraste']=='Búsqueda']
    xs=range(4)
    b.set(ylim=(-.48,.325),xticks=list(xs),yticks=[-.4,-.2,0,.2])
    b.set_xticklabels([str(r['semilla']) for r in wd]+['Media'])
    b.set_xlabel('Semilla',labelpad=9)
    b.grid(axis='y',color=LINEA)
    b.set_axisbelow(True)
    b.axhline(0,lw=1,color=GRIS)
    for x,d in enumerate(delta+[mean(delta)]):
        col=TINTA if x==3 else VERDE if d>=0 else MORADO
        b.bar(x,d,color=col,width=.58)
        b.text(x,d+(.029 if d>0 else -.035),f'{d:+.3f}' if x==3 else f'{d:+.2f}',
               color=col,ha='center',va='bottom' if d>0 else 'top',weight='bold')
    f.text(.562,.574,'JM con A* menos JM sin búsqueda, en puntos porcentuales',size=10.2,color=GRIS)
    cerrar(f,base/'efectos.png','WD es el coeficiente de decaimiento. En el panel derecho, las barras positivas favorecen a JM con A* y las negativas a JM sin búsqueda.')

    f=crear('Evolución de los tres métodos en validación',
            'Decaimiento desacoplado de 0.005  ·  Cada punto representa el promedio de tres semillas sobre 5,000 imágenes')
    h=[Line2D([],[],color=c,lw=2.6,ls=l) for c,l in zip(COLORES,TRAZOS)]
    f.legend(h,[r['metodo'] for r in resumen],ncol=3,frameon=False,loc='center',bbox_to_anchor=(.5,.687),columnspacing=3)
    for j,(key,title) in enumerate([('val_pct','Exactitud (%) · 30 épocas'),('val_ce','Entropía cruzada · últimas 11 épocas')]):
        ax=f.add_axes([.078+.492*j,.208,.397,.35])
        ax.set_title(title,fontsize=13,loc='left',weight='bold',pad=11)
        ax.grid(axis='y',color=LINEA)
        ax.set_xlabel('Época',labelpad=8)
        ax.set(xticks=range(20,31,2) if j else [1,5,10,15,20,25,30],
               xlim=(19.85,30.15) if j else (.8,30.2),ylim=(.241,.368) if j else (34,96))
        for i in (2,1,0):
            sel=[r for r in curvas if r['metodo']==resumen[i]['metodo'] and (j==0 or r['epoca']>=20)]
            ax.plot([r['epoca'] for r in sel],[r[key] for r in sel],color=COLORES[i],ls=TRAZOS[i],
                    lw=2.2,marker=['o','s','^'][i] if j else '',ms=5)
    cerrar(f,base/'validacion.png','Al cierre, Nesterov desacoplado tuvo mayor exactitud de validación y JM sin búsqueda la menor pérdida de validación.')
