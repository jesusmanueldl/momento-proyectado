"""Regenera las dos figuras y resumen.csv desde los datos publicados, sin entrenar.

Desde la raíz: python -m jm_astar.comparacion.figuras
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AQUI = Path(__file__).parent
DATOS = AQUI/'datos'
JM = 'JM-ProMo A*'
PRUEBAS = [('MNIST5k', 'steps', 'MNIST, 240 pasos'), ('MNIST5k', 'largo', 'MNIST, 960 pasos'),
           ('MNIST5k', 'cpu', 'MNIST, 200 ms de CPU'), ('Digits', 'steps', 'Dígitos, 240 pasos'),
           ('Digits', 'cpu', 'Dígitos, 160 ms de CPU')]
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 12, 'xtick.labelsize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlelocation': 'left', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def medio(x):
    """Semiancho del intervalo t del 95 % entre los cinco pliegues."""
    x = np.asarray(x)
    return stats.t.ppf(.975, len(x)-1)*x.std(axis=0, ddof=1)/len(x)**.5


def pliegues():
    d = pd.read_csv(DATOS/'corridas.csv.gz')
    d = d[d.phase == 'test'].replace({'method': {'Periodica': JM}})
    g = d.groupby(['task', 'budget', 'method', 'fold'])[['acc', 'ce']].mean()
    filas = []
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 4.7), sharey=True, sharex=True)
    fig.subplots_adjust(left=.235, right=.985, top=.84, bottom=.24, wspace=.07)
    for a, rival in zip(ax, ('AdamW', 'Nesterov')):
        a.axvline(0, color='#444444', lw=1.2)
        for i, (t, b, nombre) in enumerate(PRUEBAS):
            dif = g.loc[t, b, JM]-g.loc[t, b, rival]
            x = 100*dif.acc.to_numpy()
            assert len(x) == 5
            m, h = x.mean(), medio(x)
            filas.append(dict(prueba=nombre, rival=rival, acc_jm=100*g.loc[t, b, JM].acc.mean(),
                              acc_rival=100*g.loc[t, b, rival].acc.mean(), pp=m, lo=m-h, hi=m+h,
                              pliegues=int((x > 1e-10).sum()), delta_ce=dif.ce.mean()))
            a.plot(np.sort(x), np.full(5, i+.24), 'o', ms=5, mfc='white', mec='#6B6B6B', label='Cada pliegue' if i == 0 else None)
            a.errorbar(m, i, xerr=h, fmt='D', ms=8, color='#1B75BC', lw=2.2, label='Promedio e intervalo del 95 %' if i == 0 else None)
        a.grid(axis='x', color='#E3E8EA', lw=.7)
        a.set_axisbelow(True)
        a.set_title(f'{JM} frente a {rival}', pad=26)
        tr = a.get_xaxis_transform()
        a.text(-.08, 1.025, '← gana '+rival, transform=tr, ha='right', fontsize=10, color='#555555')
        a.text(.08, 1.025, f'gana {JM} →', transform=tr, fontsize=10, color='#555555')
    ax[0].set_ylim(4.6, -.45)
    ax[0].set_yticks(range(5), [p[2] for p in PRUEBAS])
    ax[0].set_xlim(-1.3, 2.05)
    ax[0].set_xticks([-1, 0, 1, 2])
    fig.text(.61, .125, 'Diferencia de exactitud (puntos porcentuales)', ha='center', fontsize=12)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.61, .01), ncols=2)
    fig.savefig(AQUI/'pliegues.png')
    plt.close(fig)
    tabla = pd.DataFrame(filas).round(4)
    tabla.to_csv(DATOS/'resumen.csv', index=False)
    print(tabla.to_string(index=False))


def curvas():
    d = pd.read_csv(DATOS/'curvas.csv.gz')
    f = d.groupby(['method', 'fold', 't']).ce.mean().unstack('t')
    fig, ax = plt.subplots(figsize=(7.6, 5))
    zoom = ax.inset_axes([.40, .40, .58, .50])
    for m, c, ls, lw in (('AdamW', '#D62828', '--', 2.6), (JM, '#1B75BC', '-', 3.4), ('Nesterov', '#111111', ':', 2)):
        x = f.loc[m]
        t, mu, h = x.columns.to_numpy(), x.mean().to_numpy(), medio(x)
        for a, k in ((ax, t >= 0), (zoom, t >= 60)):
            if m != 'Nesterov':
                a.fill_between(t[k], (mu-h)[k], (mu+h)[k], color=c, alpha=.12, lw=0)
            a.plot(t[k], mu[k], color=c, ls=ls, lw=lw, label=m)
        print(m, 'pérdida final', round(mu[-1], 4))
    ax.set(xlim=(-6, 246), ylim=(0, 2.65), xticks=range(0, 241, 40), xlabel='Progreso del entrenamiento (pasos)',
           ylabel='Error de la red (pérdida en prueba)')
    ax.annotate('Red sin entrenar', (1, 2.449), (14, 2.45), va='center', arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=.8))
    ax.text(238, .10, 'Red entrenada', ha='right', va='center')
    zoom.set(xlim=(56, 244), ylim=(.23, .42), xticks=[60, 120, 180, 240], yticks=[.25, .3, .35, .4])
    zoom.set_title('Acercamiento: pasos 60 a 240', fontsize=11)
    zoom.grid(axis='y', color='#E3E8EA', lw=.6)
    fig.subplots_adjust(bottom=.2)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.52, .0), ncols=3, handlelength=3)
    fig.savefig(AQUI/'curvas.png')
    plt.close(fig)


if __name__ == '__main__':
    pliegues()
    curvas()
