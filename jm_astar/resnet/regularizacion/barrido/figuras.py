
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
fg='#112e43';muted='#466174';teal='#006858';purp='#713981';rule='#dce6e9'

A,B,L,W='JM-ProMo A*','JM sin búsqueda','Nesterov','AdamW'


def grafica_pares(D,ev,base):
    fig=plt.figure(figsize=(13.2,8.6),facecolor='white')
    def tx(x,y,s,size=12,color=fg,bold=False,**kw):
     return fig.text(x,y,s,fontsize=size,color=color,fontweight='bold' if bold else 'normal',**kw)
    tx(.047,.943,'JM-PROMO A*     /     PASO 04     /     RESNET-18 EN CIFAR-10',12,teal,True)
    tx(.047,.883,'¿Qué cambia al activar A* en JM?',25,fg,True)
    tx(.047,.84,'Exactitud de validación en la época 5  ·  Semilla 810  ·  Diferencias en puntos porcentuales (pp)',13,muted)
    tx(.047,.764,'Nueve comparaciones con los mismos ajustes',14,fg,True)
    tx(.047,.728,'JM con A* menos JM sin búsqueda',11.8,muted)
    tx(.57,.764,'Con la tasa base de 0.12',14,fg,True)
    tx(.57,.728,'Exactitud de validación según el decaimiento',11.8,muted)
    a=fig.add_axes([.112,.39,.39,.255]); a.set(xlim=(0,3),ylim=(3,0));a.axis('off')
    col=LinearSegmentedColormap.from_list('d',[purp,'#f1f3f6',teal])
    for i,l in enumerate(sorted({k[1] for k in D if k[0]==A})):
     a.text(-.1,i+.5,str(l),ha='right',va='center',fontsize=12,color=fg)
     for j,d in enumerate(sorted({k[2] for k in D if k[0]==A})):
      v=D[A,l,d]['val_pct']-D[B,l,d]['val_pct']
      a.add_patch(FancyBboxPatch((j+.025,i+.045),.95,.91,boxstyle='round,pad=0,rounding_size=.05',fc=col(.5+v/2.8),ec='none'))
      a.text(j+.5,i+.50,f'{v:+.2f}'.replace('-','−'),fontsize=16,weight='bold',color=fg if abs(v)<.74 else 'white',ha='center',va='center')
      if i==0:a.text(j+.5,-.15,str(d),fontsize=12,ha='center',color=fg)
    a.text(-.1,-.15,'Tasa',ha='right',fontsize=11,weight='bold',color=muted)
    tx(.307,.354,'Decaimiento de pesos (WD)',11,muted,ha='center')
    tx(.047,.305,'Positivo favorece a A*',11.6,teal,True)
    tx(.274,.305,'Negativo favorece a JM sin búsqueda',11.2,purp,True)
    fig.add_artist(Line2D([.535,.535],[.298,.785],transform=fig.transFigure,color=rule,lw=1.2))
    b=fig.add_axes([.62,.39,.32,.255])
    b.spines[:].set_visible(False)
    b.set(xlim=(76.8,80.5),ylim=(-.62,2.66))
    b.set_yticks([2,1,0],labels=['0.0005','0.005','0.01'])
    b.set_xticks([77,78,79,80],labels=['77 %','78 %','79 %','80 %'])
    b.tick_params(length=0,labelsize=11.5,colors=fg,pad=5)
    b.grid(axis='x',color=rule,lw=.9)
    for y,d in zip([2,1,0],sorted({k[2] for k in D if k[0]==A})):
     u,v=[D[m,.12,d]['val_pct'] for m in (A,B)]
     b.plot([u,v],[y,y],color='#9baebc',lw=2,zorder=2)
     for x,other,cl,marker in [(u,v,teal,'o'),(v,u,purp,'s')]:
      b.scatter([x],[y],s=95,c=cl,marker=marker,edgecolor='white',zorder=3)
      b.text(x,y+(.25 if cl==teal else -.31),f'{x:.2f}',fontsize=11.7,color=cl,ha='center',va='center',weight='bold')
    tx(.60,.305,'●  JM-ProMo A*',11.7,teal,True);tx(.775,.305,'■  JM sin búsqueda',11.7,purp,True)
    fig.add_artist(FancyBboxPatch((.047,.112),.907,.144,transform=fig.transFigure,boxstyle='round,pad=0,rounding_size=.012',fc='#eef5f6',ec='none'))
    delta=ev[-1]['delta_medio_pp']
    tx(.069,.207,f"A* mejoró la exactitud en {ev[-1]['gana_pct']} de 9 ajustes. La diferencia media fue de {delta:+.2f} pp." ,14,fg,True)
    dif=lambda d: D[A,.12,d]['val_pct']-D[B,.12,d]['val_pct']
    tx(.069,.168,f"Con tasa 0.12, el cambio fue de {dif(.005):+.2f} pp con WD 0.005 y de {dif(.01):+.2f} pp con WD 0.01." ,12,fg)
    tx(.069,.133,'Los nueve pares comparten la misma semilla. La comparación a 30 épocas sigue abierta.',11.8,muted)
    tx(.047,.057,'Fuente   ·   Resultados_WD_barrido.zip    /    36 corridas, 180 épocas, 5,000 imágenes de validación    /    RTX 4060 Ti',10.6,muted)
    fig.savefig(base / 'pares.png',dpi=158)
    plt.close(fig)


def nueva(titulo, etiqueta, nota):
    f=plt.figure(figsize=(13.2,6.8),facecolor='white')
    f.text(.05,.93,etiqueta,size=12,weight='bold',color=teal)
    f.text(.05,.850,titulo,size=22,weight='bold',color=fg)
    f.text(.05,.795,nota,size=12,color=muted)
    return f


def estilo(a,titulo):
    a.set_title(titulo,size=13,pad=15,loc='left',weight='bold',color=fg)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,labelsize=11,colors=muted,pad=7)
    a.set_axisbelow(True)
    a.grid(axis='y',color=rule)


def evolucion(ev,base):
    f=nueva('¿Hay una ventaja inicial al activar A*?',
            'JM-PROMO A*     /     PASO 04     /     VALIDACIÓN EN CIFAR-10',
            'Izquierda · Las cuatro configuraciones elegidas al final.     Derecha · Los nueve pares de JM, con la misma tasa y WD.')
    a,b=f.add_axes([.085,.27,.39,.40]),f.add_axes([.585,.27,.37,.40])
    estilo(a,'Exactitud de los cuatro seleccionados (%)')
    estilo(b,'Efecto medio de activar A* (pp)')
    x=[r['epoca'] for r in ev]
    for m,color,mk,ls in [(L,'#b24b08','s','--'),(B,purp,'^',':'),(W,'#3567a0','D','-.'),(A,teal,'o','-')]:
        a.plot(x,[r[m] for r in ev],ls=ls,marker=mk,color=color,ms=7,lw=2.3,label=m)
    a.set(xticks=x,yticks=[45,55,65,75,85],ylim=(42,86))
    a.legend(ncol=2,frameon=False,fontsize=10.2,loc='upper left',bbox_to_anchor=(-.04,-.12))
    v=[r['delta_medio_pp'] for r in ev]
    b.bar(x,v,color=purp,width=.6)
    b.axhline(0,color=fg,lw=1)
    b.set(xticks=x,yticks=[-.4,-.3,-.2,-.1,0],ylim=(-.5,.025))
    for e,y in zip(x,v):
        b.text(e,y-.018,f'{y:.2f}'.replace('-','−'),va='top',ha='center',color=purp,weight='bold',size=11)
    b.set_xlabel('Época',color=muted,fontsize=12,labelpad=9)
    f.text(.05,.05,'Los cuatro ajustes se eligieron por pérdida de validación en la época 5. Los nueve pares comparten la semilla 810.',
           size=11.5,color=muted)
    f.savefig(base/'evolucion.png',dpi=158)
    plt.close(f)


def sonda(filas,base):
    f=nueva('¿Cuándo subió la pérdida de la sonda en el segundo paso?',
            'JM-PROMO A*     /     ANÁLISIS DE LOS REGISTROS     /     30 ÉPOCAS',
            'Porcentaje de rutas elegidas con L₂ > L₁, inferido de los contadores de poda. Tasa base máxima 0.06 en ambos ensayos.')
    a=f.add_axes([.088,.23,.62,.43])
    estilo(a,'Porcentaje por bloque de cinco épocas')
    x=list(range(1,31,5))
    a.set(xticks=x,xticklabels=[f'{j}–{j+4}' for j in x],ylim=(39,56),yticks=[40,45,50,55])
    a.set_xlabel('Épocas de entrenamiento',fontsize=11,color=muted,labelpad=9)
    for i,(wd,color,ls,mk) in enumerate([(.0005,purp,'--','s'),(.005,teal,'-','o')]):
        grupo=[r for r in filas if r['wd']==wd]
        def cuenta(k,ini=0):
            return sum(r[k] for r in grupo if not ini or r['desde']==ini)
        y=[100*cuenta('sube',ini)/cuenta('decisiones',ini) for ini in x]
        a.plot(x,y,ls=ls,marker=mk,ms=8,lw=2.3,color=color,label=f'WD {wd}')
        n,total=cuenta('sube'),cuenta('decisiones')
        yy=.635-i*.245
        f.text(.765,yy,f'WD {wd}',color=color,weight='bold',size=13)
        f.text(.765,yy-.075,f'{100*n/total:.2f} %',size=23,color=fg,weight='bold')
        f.text(.765,yy-.12,f'{n:,} de {total:,} decisiones',size=11,color=muted)
    a.legend(ncol=2,loc='upper right',bbox_to_anchor=(1.05,1.21),frameon=False,fontsize=11)
    f.text(.05,.055,'Cada decisión compara dos pérdidas en la misma sonda de entrenamiento. El registro permite inferir el signo, sin medir la magnitud.',
           color=muted,size=11)
    f.savefig(base/'sonda.png',dpi=158)
    plt.close(f)


def graficar(D,ev,registro,base):
    grafica_pares(D,ev,base)
    evolucion(ev,base)
    sonda(registro,base)
