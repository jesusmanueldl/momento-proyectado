"""Gráficas del estudio de ResNet-18. Usar analizar.py --grafica."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from statistics import mean

TINTA, SUAVE, REGLA = '#102e40', '#445f71', '#dce6eb'
AZUL, NARANJA, UVA, VERDE = '#295dbc', '#b24c12', '#8045ac', '#00776a'
COLORES = [AZUL,NARANJA,UVA,VERDE]
ORDEN = [1,3,2,0]
MARCAS = ['o','s','^']
TRAZOS = [(0,(6,2)),'-',(0,(2,1.5)),'-']


def pagina(numero, titulo, nota, alto=5.4):
    fig=plt.figure(figsize=(12,alto),facecolor='white')
    fig.text(.045,1-.35/alto,f'RESNET-18   /   CIFAR-10                                      {numero:02d}    ·    JM-ProMo A*',
             weight='bold',color=VERDE,size=11)
    fig.text(.045,1-.85/alto,titulo,size=20,weight='bold')
    fig.text(.045,1-1.19/alto,nota,size=11.8,color=SUAVE)
    return fig


def panel(fig,pos,titulo,eje='y'):
    a=fig.add_axes(pos)
    a.set_title(titulo,loc='left',fontsize=13,weight='bold',pad=13)
    a.grid(axis=eje,color=REGLA,lw=.85)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=6)
    return a


def cerrar(fig,destino,pie):
    fig.text(.045,.23/fig.get_figheight(),pie,fontsize=10.6,color=SUAVE)
    fig.savefig(destino,dpi=145,metadata={'Software':'JM-ProMo'},pil_kwargs={'compress_level':8})
    plt.close(fig)


def leyenda(fig,metodos,y):
    h=[Line2D([0],[0],color=c,ls=l,lw=2.7) for c,l in zip(COLORES,TRAZOS)]
    fig.legend(h,metodos,ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,y),
               fontsize=11.8,handlelength=2.6,columnspacing=2.6)


def portada(base,metodos,semillas,pruebas,filas):
    f=pagina(1,'Exactitud de prueba tras 30 épocas',
             '12 entrenamientos  ·  10,000 imágenes de prueba  ·  Misma partición para las tres semillas',5.15)
    a=panel(f,[.209,.212,.514,.465],'','x')
    a.set(xlim=(89.96,92.51),ylim=(-.55,3.55),xticks=[90,90.5,91,91.5,92,92.5])
    a.set_yticks([])
    for col,t in [(.811,'Media'),(.932,'Pérdida')]:
        f.text(col,.707,t,weight='bold',color=SUAVE,ha='right',size=11)
    for y,i in enumerate(ORDEN[::-1]):
        m,c=metodos[i],COLORES[i]
        yy=.212+.465*(y+.55)/4.1
        f.text(.045,yy,m,color=c,va='center',weight='bold',size=12.3)
        a.plot([min(pruebas[m]),max(pruebas[m])],[y,y],color=c,lw=2,alpha=.35)
        for j,x in enumerate(pruebas[m]):
            a.scatter(x,y+(-.26,.26,0)[j],color=c,s=63,marker=MARCAS[j],zorder=3)
        a.scatter(mean(pruebas[m]),y,marker='D',s=88,facecolors=TINTA,edgecolors='white',lw=1.2,zorder=4)
        f.text(.811,yy,f"{filas[i]['exactitud_pct']:.3f} %",ha='right',va='center',weight='bold',size=12)
        f.text(.932,yy,f"{filas[i]['ce']:.4f}",ha='right',va='center',size=12)
    h=[Line2D([],[],marker=mk,color=TINTA,ls='',ms=7) for mk in MARCAS+['D']]
    f.legend(h,[f'Semilla {s}' for s in semillas]+['Media'],frameon=False,ncol=4,loc='center',
             bbox_to_anchor=(.44,.714),handletextpad=.2,fontsize=10.3,columnspacing=1.1)
    cerrar(f,base/'comparacion.png','Eje ampliado en porcentaje. La línea une el mínimo y el máximo observados. En la pérdida, un valor menor es mejor.')


def evolucion(base,metodos,epocas):
    f=pagina(2,'Cómo cambiaron la exactitud y la pérdida',
             'Validación al cierre de cada época  ·  Media de tres semillas  ·  Sin suavizado',8.3)
    leyenda(f,metodos,.795)
    for j,(key,title,limits,zoom) in enumerate([
        ('val_pct','Exactitud (%)',(35,96),(85.5,93.2)),
        ('val_ce','Entropía cruzada',(0.20,1.75),(.24,.425))]):
        for k in [0,1]:
            x0=20 if k else 1
            a=panel(f,[.078+.489*j,.128 if k else .495,.394,.233],
                    (title+'  ·  '+('épocas 20–30' if k else 'épocas 1–30')))
            a.set(xlim=(x0,30),ylim=zoom if k else limits,
                  xticks=range(20,31,2) if k else [1,5,10,15,20,25,30])
            if k:
                a.set_xlabel('Época',labelpad=7)
            else:
                a.axvspan(20,30,color='#e9f1f5',zorder=-2)
            for i,m in enumerate(metodos):
                ys=[r[key] for r in epocas if r['metodo']==m]
                a.plot(range(x0,31),ys[x0-1:],ls=TRAZOS[i],lw=2.1,color=COLORES[i],
                       marker=['s','^','D','o'][i] if k else '',ms=4.3,clip_on=False)
    cerrar(f,base/'figuras/evolucion.png','Las gráficas inferiores amplían la franja sombreada. Las métricas de prueba se calcularon solo al terminar el entrenamiento.')


def pares(base,semillas,comparaciones):
    f=pagina(3,'Diferencias de exactitud por semilla',
             'Diferencia de exactitud de prueba en puntos porcentuales  ·  A* menos cada referencia',5.25)
    a=panel(f,[.212,.208,.574,.435],'','x')
    a.set(xlim=(-2.05,.65),ylim=(-.5,2.5),xticks=[-2,-1.5,-1,-.5,0,.5])
    a.axvspan(0,.65,color='#e7f6f1',zorder=-2)
    a.axvline(0,color='#4b6474',lw=1.3)
    a.set_yticks([])
    a.text(-1.96,2.71,'Favorece a la referencia',color=SUAVE,weight='bold',size=11)
    a.text(.08,2.71,'Favorece a A*',color=VERDE,weight='bold',size=11)
    f.text(.932,.672,'Media',weight='bold',color=SUAVE,ha='right',size=11)
    for y,i in enumerate([1,0,2]):
        c=comparaciones[i]
        yy=.208+.435*(y+.5)/3
        f.text(.045,yy,c['referencia'],weight='bold',size=12,va='center')
        for j,s in enumerate(semillas):
            v=c[f'pp_{s}']
            h=y+(.24-j*.24)
            col=VERDE if v>0 else '#586782'
            a.plot([0,v],[h,h],color=col,lw=2)
            a.scatter(v,h,s=58,color=col,marker=MARCAS[j],zorder=4)
        f.text(.932,yy,f"{c['pp_media']:+.3f} pp",ha='right',va='center',size=12,weight='bold')
    h=[Line2D([],[],marker=mk,color=TINTA,ls='',ms=7) for mk in MARCAS]
    f.legend(h,[f'Semilla {s}' for s in semillas],frameon=False,ncol=3,loc='center',
             bbox_to_anchor=(.49,.73),handletextpad=.3,fontsize=11,columnspacing=2.2)
    cerrar(f,base/'figuras/pares.png','Las comparaciones usan la misma semilla en ambos métodos. La longitud de cada segmento representa la diferencia frente a cero.')


def recursos(base,metodos,filas,tiempos,libres):
    f=pagina(4,'Tiempo de entrenamiento y memoria en GPU',
             'NVIDIA GeForce RTX 4060 Ti  ·  Lote de 64 imágenes  ·  703 actualizaciones por época',5.2)
    a=panel(f,[.207,.219,.303,.409],'Segundos por época','x')
    b=panel(f,[.661,.219,.274,.409],'Memoria máxima (MiB)','x')
    a.set(xlim=(40,45.1),xticks=[40,41,42,43,44,45])
    b.set(xlim=(0,2200),xticks=[0,500,1000,1500,2000])
    for ax in (a,b):
        ax.set(yticks=[],ylim=(-.5,3.5))
    for y,i in enumerate(ORDEN[::-1]):
        m,c=metodos[i],COLORES[i]
        yy=.219+.409*(y+.5)/4
        f.text(.045,yy,m,weight='bold',va='center',size=12,color=c)
        vals=[tiempos[m][p] for p in sorted(libres)]
        a.plot([min(vals),max(vals)],[y,y],color=c,lw=2,alpha=.4)
        a.scatter(vals,[y]*len(vals),s=24,color=c,alpha=.21,edgecolors='none')
        a.scatter(mean(vals),y,marker='D',s=86,color=TINTA,zorder=4,edgecolors='white')
        f.text(.575,yy,f'{mean(vals):.2f}',size=12,weight='bold',va='center',ha='right')
        pico=filas[i]['max_MiB']
        b.barh(y,pico,color=c,height=.59)
        b.text(pico-65,y,f'{pico:,.0f}',ha='right',va='center',size=11,color='white',weight='bold')
    f.text(.045,.099,'Cada punto es una época y el rombo marca la media. El pico de memoria incluye los datos residentes en PyTorch.',color=SUAVE,size=10.5)
    cerrar(f,base/'figuras/recursos.png','Tiempo sobre 89 épocas por método. Se excluye la época 29 de la semilla 822 en los cuatro métodos por una suspensión.')


def busqueda(base,bloques):
    f=pagina(5,'Qué tasas eligió A* durante el entrenamiento',
             '3,159 decisiones de dos pasos  ·  Seis bloques de cinco épocas  ·  Semillas 820, 821 y 822',5.55)
    a=panel(f,[.076,.244,.387,.4],'Veces que se eligió ×2 (%)')
    b=panel(f,[.592,.244,.365,.4],'Tasa media del primer paso')
    x=range(6)
    for ax in (a,b):
        ax.set_xticks(x,[f"{r['inicio']}–{r['fin']}" for r in bloques],size=10)
        ax.set_xlabel('Épocas',labelpad=9)
    a.set_ylim(-2,54)
    b.set_ylim(0,.06)
    b.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    v=[r['paso1_doble_pct'] for r in bloques]
    a.bar(x,v,color=VERDE,width=.65)
    for j,h in enumerate(v):
        a.text(j,h+1.35,f'{h:.1f}',size=10,weight='bold',ha='center')
    a.plot(x,[r['paso2_doble_pct'] for r in bloques],color=UVA,lw=2,marker='o',ms=5)
    a.text(-.31,47.9,'Barras    Primer paso',color=VERDE,size=10.5,weight='bold')
    a.text(-.31,41.4,'Línea      Segundo paso',color=UVA,size=10.5,weight='bold')
    for key,col,ls,marker,label in [('base1',AZUL,'--','s','Programada'),('aplicada1',VERDE,'-','o','Aplicada')]:
        b.plot(x,[r[key] for r in bloques],c=col,marker=marker,lw=2.3,ls=ls,ms=6,label=label)
    b.legend(loc='upper right',frameon=False,fontsize=10.5)
    cerrar(f,base/'figuras/tasas.png','La tasa aplicada se calcula en cada decisión antes de promediar. El calendario reduce la tasa base incluso cuando se elige ×2.')


def poda(base,frecuencias):
    f=pagina(6,'Cuánto trabajo hizo la búsqueda en cada decisión',
             '3,159 decisiones  ·  Altura en porcentaje de decisiones y etiquetas en número de casos.',5.5)
    for j,(clave,title,etiqueta,limite) in enumerate([
        ('expanded','Gradientes de segundo nivel','Gradientes calculados de 3 posibles',100),
        ('completed','Rutas completas','Rutas evaluadas de 9 posibles',50)]):
        a=panel(f,([.085,.234,.31,.44] if j==0 else [.51,.234,.445,.44]),title)
        grupo=[r for r in frecuencias if r['metrica']==clave]
        xs=[r['cantidad'] for r in grupo]
        a.bar(xs,[r['porcentaje'] for r in grupo],color=AZUL if j==0 else VERDE,width=.62)
        a.set(xticks=xs,ylim=(0,limite))
        a.yaxis.set_major_formatter(FormatStrFormatter('%.0f%%'))
        a.set_xlabel(etiqueta,labelpad=9)
        for r in grupo:
            a.text(r['cantidad'],r['porcentaje']+limite*.025,f"{r['decisiones']:,}",ha='center',weight='bold',size=10)
    cerrar(f,base/'figuras/poda.png','Cada panel agrupa las mismas decisiones. El coste del primer gradiente es común a las nueve rutas y queda fuera del recuento.')


def generar(base,metodos,semillas,libres,pruebas,filas,epocas,bloques,comparaciones,tiempos,frecuencias):
    (base/'figuras').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'text.color':TINTA,'axes.titlecolor':TINTA,'axes.labelcolor':SUAVE,
                         'xtick.color':SUAVE,'ytick.color':SUAVE,
                         **{f'axes.spines.{lado}':False for lado in ['top','left','bottom','right']}})
    portada(base,metodos,semillas,pruebas,filas)
    evolucion(base,metodos,epocas)
    pares(base,semillas,comparaciones)
    recursos(base,metodos,filas,tiempos,libres)
    busqueda(base,bloques)
    poda(base,frecuencias)
