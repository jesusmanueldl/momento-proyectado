"""Mapa de diferencias emparejadas frente a cinco referencias."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def draw(folder, pairs, blocks):
    fig = plt.figure(figsize=(12, 8.1), facecolor='#f9fbfd')
    navy, gray, teal, rust = '#102941', '#495f74', '#006859', '#9c361b'
    def text(x, y, content, size, color=navy, bold=False, align='left'):
        fig.text(x, y, content, va='center', ha=align, fontsize=size,
                 fontweight='bold' if bold else 'normal', color=color)

    text(.04, .943, '¿Cuándo conviene activar A*?', 23, bold=True)
    text(.04, .886, 'Exactitud de la regla de conflicto menos la de cada referencia, en puntos porcentuales.', 12, gray)
    text(.04, .836, 'Verde · gana la regla', 11, teal, True)
    text(.245, .836, 'Naranja · gana la referencia', 11, rust, True)
    text(.55, .836, 'Debajo de cada diferencia se indican los pliegues ganados.', 10, gray)
    methods = ['AdamW', 'Periodica', 'Azar', 'DosInmediatas', 'SinBusqueda']
    names = ['AdamW', 'A* cada 20 pasos', 'A* al azar', 'Dos decisiones', 'Sin búsqueda']
    labels = ['CPU · 5 procesos', 'CPU · 1 proceso', '240 pasos']
    xs = [.295+.146*i for i in range(5)]
    for x, label in zip(xs, names):
        text(x, .769, label, 10.8, bold=True, align='center')
    for k,(task, title) in enumerate([('MNIST5k','MNIST 5k · MLP'),('Digits','Digits · CNN')]):
        top = .722-.322*k
        text(.04, top, title, 13, bold=True)
        for j, budget in enumerate(['cpu','serie','steps']):
            y = top-.059-.081*j
            text(.04, y, labels[j], 11, gray)
            for x, method in zip(xs,methods):
                group = pairs[(pairs.task==task)&(pairs.budget==budget)&(pairs.reference==method)]
                a = group.pp.mean()
                wins = int((group.pp>1.e-10).sum())
                color = teal if a>0 else rust
                box = FancyBboxPatch((x-.068,y-.034),.136,.068, boxstyle='round,pad=.002,rounding_size=.007',
                                     transform=fig.transFigure, linewidth=0, facecolor=color,
                                     alpha=.052+.155*min(abs(a),1.))
                fig.add_artist(box)
                label = f'{a:+.3f}' if abs(a)>=.0005 else ('≈ 0' if a else '0.000')
                text(x,y+.010,label,14,color,True,'center')
                text(x,y-.017,f'{wins}/5',9.4,gray,False,'center')
    text(.04,.101,'MNIST 5k · 200 ms por hilo     /     Digits · 160 ms por hilo     /     10 semillas por pliegue.',10.3,gray)
    text(.04,.059,'La ejecución en serie reutiliza las tasas. En «Dos decisiones» cada tasa se elige por separado. Los colores solo indican el signo.',10,gray)
    fig.savefig(folder/'comparacion.png',dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(12,4.6),facecolor='white')
    fig.subplots_adjust(top=.70,left=.088,right=.965,bottom=.23,wspace=.27)
    text(.04,.92,'Buscar ahora o esperar 20 pasos',19,bold=True)
    text(.04,.82,'Reducción media de pérdida de validación frente a sortear el momento de búsqueda. Valores positivos favorecen la regla.',10.6,gray)
    for ax,task in zip(axes,['MNIST5k','Digits']):
        part = blocks[blocks.task==task]
        means = part.groupby('fold')[['gain','matched']].mean()*1000
        ax.axhline(0,lw=1,color=gray)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e5ebef')
        ax.bar(np.arange(5)-.18,means.gain,width=.35,color=teal,label='Moneda justa')
        ax.bar(np.arange(5)+.18,means.matched,width=.35,color='#597ea7',label='Misma frecuencia por posición')
        ax.set_title('MNIST 5k' if task=='MNIST5k' else 'Digits',loc='left',color=navy,fontweight='bold')
        ax.set_xticks(range(5),[f'Pliegue {i+1}' for i in range(5)])
        ax.tick_params(length=0,colors=gray,labelsize=9,pad=5)
        ax.spines[:].set_visible(False)
        ax.set_ylabel('Milésimas de pérdida',color=gray,fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.045),frameon=False,ncol=2)
    fig.savefig(folder/'bloques.png',dpi=145)
    plt.close(fig)
