"""Figuras reproducibles del control 06. Se invoca desde analizar.py --figuras."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from statistics import mean

INK, MUTED, GRID = '#102F43', '#405D6B', '#DBE5EA'
COLORS = ['#3058A2','#6F5499','#007666','#BD510B','#A0285B','#5A7180']
NAMES = ['Nesterov desacoplado','JM sin búsqueda','JM-ProMo A*','AdamW   0.0036  ·  WD 0.15',
         'AdamW   0.0018  ·  WD 0.15','AdamW   0.0018  ·  WD 0.01']


def header(fig,title,sub):
    fig.text(.044,.93,'RESNET-18    /    CIFAR-10      •      CONTROL 06',fontsize=10,weight='bold',color=COLORS[2])
    fig.text(.044,.847,title,fontsize=20,weight='bold')
    fig.text(.044,.782,sub,fontsize=11,color=MUTED)


def dibujar(root,groups,keys,series):
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':INK,
                         'xtick.color':MUTED,'ytick.color':INK,'axes.labelcolor':MUTED,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.bottom':False,'axes.spines.left':False,
                         'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
    fig = plt.figure(figsize=(11,5.7))
    header(fig,'Ambas variantes de JM superan a AdamW en cada semilla',
           'Exactitud de prueba en la época 30  ·  JM y Nesterov usan tasa 0.06 y WD 0.005.')
    ax=fig.add_axes([.315,.21,.53,.495])
    ax.set(xlim=(90,92.55),ylim=(-.5,5.5),yticks=range(6),yticklabels=NAMES[::-1])
    ax.tick_params(axis='y',pad=15)
    ax.grid(axis='x',color=GRID)
    ax.axhspan(2.5,3.5,color='#E7F5EF',zorder=-1)
    ax.axhline(2.5,color=GRID)
    for i,key in enumerate(keys):
        y=5-i
        vals=[groups[key][s]['test_pct'] for s in (820,821,822)]
        ax.plot([min(vals),max(vals)],[y,y],lw=2.2,color=COLORS[i],alpha=.6)
        for j,marker in enumerate('os^'):
            ax.plot(vals[j],y+.17*(1-j),marker,ms=8,mec='white',mew=.7,color=COLORS[i])
        ax.text(92.68,y,f'{mean(vals):.3f} %',color=COLORS[i],va='center',weight='bold',fontsize=12)
    ax.text(92.68,5.6,'MEDIA',color=MUTED,weight='bold',fontsize=9)
    ax.set_xlabel('Exactitud (%)',labelpad=7)
    fig.legend([Line2D([],[],marker=m,ls='',color=INK,ms=7) for m in 'os^'],
               ['820','821','822'],loc='lower left',bbox_to_anchor=(.03,.018),
               ncol=3,frameon=False,handletextpad=.2,columnspacing=1)
    fig.text(.32,.053,'Cada símbolo representa una semilla. La línea une el mínimo y el máximo.',color=MUTED,fontsize=10)
    fig.savefig(root/'prueba.png',dpi=158)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,5.8))
    header(fig,'El orden de los tres ajustes de AdamW se invierte',
           'Validación media de tres semillas durante el entrenamiento de 30 épocas. Cada línea usa un ajuste fijo.')
    fig.subplots_adjust(left=.07,bottom=.19,right=.967,top=.595,wspace=.22)
    for i in [5,4,3]:
        records=[r for r in series if r['metodo']==keys[i]]
        for j,ax in enumerate(axes):
            vals=[r['val_pct'] for r in records]
            x=list(range(1,31))
            start=19 if j else 0
            ax.plot(x[start:],vals[start:],label=NAMES[i].split('   ')[1],lw=2.3,
                    color=COLORS[i],marker=['o','s','^'][i-3],ms=4.8,markevery=1 if j else 3)
            ax.grid(color=GRID)
            ax.set_xticks([20,22,24,26,28,30] if j else [1,5,10,15,20,25,30])
            ax.set_xlabel('Época',labelpad=9)
    for ax,title in zip(axes,['Exactitud de validación (%)','Detalle de las épocas 20 a 30 (%)']):
        ax.set_title(title,loc='left',color=INK,fontsize=12,weight='bold',pad=12)
    axes[0].axvspan(20,30,color='#EEF3F6',zorder=-2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.50,.717),ncol=3,frameon=False)
    fig.text(.045,.045,'La tasa 0.0036 con WD 0.15 encabeza la media desde la época 27 hasta el cierre. La prueba se evalúa al final.',color=MUTED,fontsize=10)
    fig.savefig(root/'validacion.png',dpi=158)
    plt.close(fig)
