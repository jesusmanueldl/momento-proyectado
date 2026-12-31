"""Figuras para la repetición de regularización. Usar analizar.py --figuras."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv

INK,GRAY,GRID='#132f42','#496075','#dbe5ea'
GREEN,PLUM,ORANGE,BLUE='#007763','#784cab','#b04a0b','#305eb5'
LABELS=['JM-ProMo A* · 0.005','JM-ProMo A* · 0.0005','Nesterov','AdamW']
COLS=[GREEN,PLUM,ORANGE,BLUE]
STYLE=['-','--','-.',':']


def pagina(titulo,nota):
    f=plt.figure(figsize=(12,5.8))
    f.text(.045,.923,'JM-PROMO A*    /    RESNET-18    /    CIFAR-10',size=11,weight='bold',color=GREEN)
    f.text(.045,.83,titulo,size=20,weight='bold')
    f.text(.045,.764,nota,size=11.6,color=GRAY)
    return f


def save(f,base,nombre,pie):
    f.text(.045,.048,pie,size=10.7,color=GRAY)
    f.savefig(base/nombre,dpi=145,pil_kwargs={'compress_level':8})
    plt.close(f)


def dibujar(base,resumen,epocas,contrastes):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,
        'axes.labelcolor':GRAY,'axes.titlecolor':INK,'xtick.color':GRAY,'ytick.color':GRAY,
        'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':7,
        **{f'axes.spines.{i}':False for i in ('left','top','bottom','right')}})
    f=pagina('La exactitud de JM-ProMo A* mejoró en las tres semillas',
             '30 épocas por corrida   ·   10,000 imágenes de prueba   ·   La tasa máxima de JM se mantuvo en 0.06')
    with (base/'datos/corridas.csv').open(encoding='utf8') as inp:
        runs=list(csv.DictReader(inp))
    ax=f.add_axes([.122,.212,.35,.4])
    ax.set(xlim=(89.98,92.73),ylim=(-.52,2.52),xticks=[90,90.5,91,91.5,92,92.5])
    ax.grid(axis='x',color=GRID)
    ax.set_yticks([2,1,0],[r['semilla'] for r in runs],weight='bold')
    ax.set_xlabel('Exactitud de prueba (%)',labelpad=7)
    f.text(.045,.656,'Semilla',weight='bold',size=11)
    f.text(.164,.656,'WD 0.0005',color=PLUM,weight='bold')
    f.text(.294,.656,'WD 0.005',color=GREEN,weight='bold')
    f.text(.536,.656,'Cambio',weight='bold',ha='right')
    for j,r in enumerate(runs):
        k=2-j
        nuevo=float(r['test_pct'])
        dif=contrastes[0]['pp_'+r['semilla']]
        viejo=nuevo-dif
        ax.plot([viejo,nuevo],[k,k],color='#92aab8',lw=2.5)
        for v,c,mk in [(viejo,PLUM,'s'),(nuevo,GREEN,'o')]:
            ax.scatter(v,k,s=80,color=c,marker=mk,zorder=4)
            ax.text(v,k+.17,f'{v:.2f}',ha='center',color=c,size=11,weight='bold')
        f.text(.536,.212+.4*(k+.52)/3.04,f'{dif:+.2f} pp',ha='right',va='center',weight='bold',color=GREEN)
    f.add_artist(Line2D([.562,.562],[.185,.71],transform=f.transFigure,color=GRID))
    for i,(x,label) in enumerate(zip([.593,.852,.95],['Método','Media','Pérdida'])):
        f.text(x,.656,label,ha='right' if i else 'left',weight='bold')
    for k,i in enumerate([0,2,1,3]):
        y=.54-.095*k
        f.text(.593,y,LABELS[i],color=COLS[i],weight='bold',size=11)
        f.text(.852,y,f"{resumen[i]['prueba_pct']:.3f} %",ha='right',weight='bold')
        f.text(.95,y,f"{resumen[i]['prueba_ce']:.4f}",ha='right')
    save(f,base,'prueba.png','WD indica el coeficiente de decaimiento. Los tres controles proceden del estudio original. Las diferencias se calculan sin redondear.')
    f=pagina('La ventaja apareció al final del entrenamiento',
             'Validación sobre 5,000 imágenes   ·   Media de tres semillas   ·   Cada punto es una época, sin suavizado')
    figlegend=[Line2D([],[],color=c,lw=2.6,ls=l) for c,l in zip(COLS,STYLE)]
    f.legend(figlegend,LABELS,ncol=4,loc='center',bbox_to_anchor=(.5,.686),frameon=False,fontsize=11.2)
    for j in [0,1]:
        a=f.add_axes([.078+.495*j,.197,.39,.368])
        a.set_title(['Cambio de exactitud frente a JM original (pp)','Entropía cruzada de validación'][j],weight='bold',fontsize=12,pad=12)
        a.grid(axis='y',color=GRID)
        a.set_xlabel('Época',labelpad=6)
        def serie(k,campo):
            return [r[campo] for r in epocas if r['metodo']==resumen[k]['metodo']]
        if j==0:
            ys=[v-w for v,w in zip(serie(0,'val_pct'),serie(1,'val_pct'))]
            a.axhline(0,color=GRAY,lw=1)
            a.fill_between(range(1,31),ys,0,where=[y>=0 for y in ys],interpolate=True,color='#d8eee8')
            a.fill_between(range(1,31),ys,0,where=[y<0 for y in ys],interpolate=True,color='#f1eafb')
            a.plot(range(1,31),ys,color=GREEN,lw=2,marker='o',ms=3.7)
            a.set(xlim=(1,30.4),ylim=(-3.1,2.45),xticks=[1,5,10,15,20,25,30])
            a.text(23,2.02,'+1.85 pp',color=GREEN,weight='bold',size=10)
        else:
            for i in [3,1,2,0]:
                a.plot(range(20,31),serie(i,'val_ce')[19:],ls=STYLE[i],lw=2.2,marker=['o','s','^','D'][i],ms=4.5,color=COLS[i])
            a.set(xlim=(19.9,30.1),ylim=(.245,.407),xticks=range(20,31,2))
    save(f,base,'validacion.png','Izquierda, diferencia entre las dos configuraciones de JM en las 30 épocas. Derecha, pérdida en las últimas 11 épocas. Menos es mejor.')
