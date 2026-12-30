"""Reconstruye los resúmenes y las figuras a partir de los CSV de cada corrida."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = '#142F44'
GREEN = '#00786A'
RUST = '#BD4F24'
GREY = '#516A7B'
NAMES = ['Dígitos · CNN','Dígitos · MLP','Sintético · MLP','WDBC · MLP','Wine · MLP']
TASKS = ['Digits-CNN','Digits-MLP','Sintetico-MLP','WDBC-MLP','Wine-MLP']
METHODS = ['AdamW','Nesterov','V4.1','V4.4','Astar']
LABELS = ['AdamW','Nesterov','V4.1','V4.4','V4.1 + A*']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                     'axes.labelcolor':INK,'xtick.color':GREY,'ytick.color':INK,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})


def load(folder, name):
    return pd.read_csv(folder/(name+'.csv'))


def summary(folder):
    dfs = []
    for label,n in [('steps',625),('cpu',125)]:
        d = load(folder,'prueba_'+label)
        a = load(folder,'ajuste_'+label)
        assert len(d)==n and len(a)==n*14//5
        assert not d.duplicated(['task','fold','method','seed']).any()
        assert not set(d.seed)&set(a.seed)
        keys = ['task','fold','method']
        best = a.groupby(keys+['lr']).ce.mean().reset_index()
        best = best.loc[best.groupby(keys).ce.idxmin()]
        rates = d.merge(best, on=keys, suffixes=('','_val'))
        assert np.allclose(rates.lr,rates.lr_val) and len(rates)==n
        dfs.append(d)
    both = pd.concat(dfs,ignore_index=True)
    avg = both.groupby(['budget','task','method']).agg(
        accuracy=('acc','mean'), F1=('f1','mean'), CE=('ce','mean'),
        cpu_s=('cpu_s','mean'), steps=('steps','mean'), runs=('seed','size'))
    avg.to_csv(folder/'resumen.csv')
    fixed = dfs[0]
    index = ['task','fold','seed']
    base = fixed[fixed.method=='V4.1'].set_index(index).sort_index()
    mech = load(folder,'mecanismo').set_index(index).sort_index()
    assert base.index.equals(mech.index) and np.allclose(base.ce,mech.ce41)
    assert mech.error.max()<1.e-10 and mech.steps.sum()==30000
    paired = fixed.groupby(['task','fold','method'])[['acc','ce']].mean().unstack()
    delta = paired.xs('V4.4',axis=1,level=1)-paired.xs('V4.1',axis=1,level=1)
    delta.to_csv(folder/'por_pliegue.csv')
    effect = delta.groupby('task').agg(delta_pp=('acc',lambda x:100*x.mean()),
        win=('acc',lambda x:(x>1.e-12).sum()),delta_ce=('ce','mean'))
    effect['pasa']=(effect.win>=4)&(effect.delta_pp>=.20)&(effect.delta_ce<=0)
    effect.to_csv(folder/'criterio.csv')
    astar = load(folder,'control_astar')
    audit = astar[astar.method=='Astar'].set_index(index).sort_index()
    original = fixed[fixed.method=='Astar'].set_index(index).sort_index()
    assert audit.index.equals(original.index) and np.allclose(audit.ce,original.ce)
    assert audit.checks.sum()==1500 and audit.max_error.max()<1.e-9
    print(effect.to_string())
    print(avg.round(6).to_string())
    return avg,delta


def heading(fig, title, sub):
    fig.text(.03,.93,title,fontsize=16,fontweight='bold')
    fig.text(.03,.865,sub,fontsize=10,color=GREY)


def export(fig, out, name):
    fig.savefig(out/(name+'.png'),dpi=165,facecolor='white')
    plt.close(fig)


def mechanism(folder,out):
    df = load(folder,'sondas')
    selected = df[df.opposite==1]
    fig,ax=plt.subplots(figsize=(10,3.9))
    fig.subplots_adjust(left=.215,right=.86,bottom=.22,top=.77)
    heading(fig,'La corrección beneficia sobre todo al lote que generó el gradiente',
            f'{len(selected)} pasos con capas en desacuerdo, entre {len(df):,} pasos con una segunda medición.')
    for j,(key,label,color) in enumerate([('delta_batch','Lote actual',GREEN),('delta_probe','Sonda separada',RUST)]):
        y=1-j
        hits=int((selected[key]<-1.e-12).sum())
        share=100*hits/len(selected)
        ax.barh(y,100,height=.46,color='#E9EFF1')
        ax.barh(y,share,height=.46,color=color)
        ax.text(share-2,y,f'{hits} de {len(selected)}',ha='right',va='center',color='white',fontweight='bold')
        ax.text(102,y,f'{share:.1f} %',va='center',color=color,fontsize=13,fontweight='bold')
    ax.set_yticks([1,0],['Lote actual','Sonda separada'])
    ax.set_xticks([0,25,50,75,100],['0 %','25 %','50 %','75 %','100 %'])
    ax.set_xlim(0,100); ax.set_ylim(-.49,1.49); ax.tick_params(length=0,pad=8)
    fig.text(.03,.055,'Fracción de pasos en que V4.4 redujo más la pérdida que V4.1. Ambos lotes proceden del entrenamiento.',fontsize=9,color=GREY)
    export(fig,out,'mecanismo')


def paired_graph(delta,out):
    fig,ax=plt.subplots(figsize=(10,5.1))
    fig.subplots_adjust(left=.208,right=.95,bottom=.245,top=.78)
    heading(fig,'La ventaja de proyectar por capa depende de la partición',
            'V4.4 menos V4.1 en puntos porcentuales de exactitud. Mismas 240 actualizaciones.')
    ax.axvline(0,color=GREY,lw=1.2)
    for i,task in enumerate(TASKS):
        vals=100*delta.loc[task].acc.to_numpy()
        ax.plot([vals.min(),vals.max()],[i,i],color='#A4B9BB',lw=2)
        ax.scatter(vals,np.full(5,i)+np.linspace(-.12,.12,5),s=40,color='#8FA9B7',edgecolor='white',zorder=4)
        ax.scatter([vals.mean()],[i],s=92,marker='D',color=GREEN if vals.mean()>=0 else RUST,edgecolor='white',zorder=5)
        ax.text(.63,i,f'{vals.mean():+.2f}',va='center',fontweight='bold')
    ax.set_xlim(-.82,.77);ax.set_ylim(4.5,-.5)
    ax.set_yticks(range(5),NAMES);ax.set_xticks(np.arange(-.8,.61,.2))
    ax.tick_params(length=0,pad=8)
    ax.grid(axis='x',color='#DBE6E9',lw=.6);ax.set_axisbelow(True)
    ax.set_xlabel('Favorece a V4.1                     Diferencia (pp)                     Favorece a V4.4',labelpad=8)
    fig.text(.03,.052,'Cada círculo representa un pliegue de prueba. El rombo y la cifra a la derecha muestran la media de los cinco pliegues.',fontsize=9,color=GREY)
    export(fig,out,'pliegues')


def budget_graph(avg,out):
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.55))
    fig.subplots_adjust(left=.117,right=.963,bottom=.22,top=.71,wspace=.33)
    heading(fig,'Dígitos con CNN · dos formas de comparar los métodos',
            'Cada punto resume 25 entrenamientos. Los ejes de las métricas se muestran ampliados.')
    for ax,key,title in zip(axes,['accuracy','CE','cpu_s'],['Exactitud (%) ↑','Pérdida ↓','Tiempo CPU (ms) ↓']):
        ax.set_title(title,fontweight='bold',fontsize=11,color=INK,pad=12)
        for i,m in enumerate(METHODS):
            vals=[avg.loc[(budget,'Digits-CNN',m),key] for budget in ('steps','cpu')]
            vals=np.array(vals)*{'accuracy':100,'CE':1,'cpu_s':1000}[key]
            ax.plot(vals,[i,i],color='#BBD0D3',lw=2)
            ax.scatter(vals[0],i,s=66,color=GREEN,edgecolor='white',zorder=3)
            ax.scatter(vals[1],i,s=57,color=RUST,edgecolor='white',marker='D',zorder=4)
        ax.set_yticks(range(5),LABELS if ax is axes[0] else ['']*5)
        ax.set_ylim(4.6,-.6);ax.margins(x=.12)
        ax.grid(axis='x',color='#DDE8EB');ax.set_axisbelow(True);ax.tick_params(length=0,pad=6,labelsize=9)
        ax.locator_params(axis='x',nbins=4)
    fig.text(.118,.065,'●  240 pasos',fontweight='bold',color=GREEN)
    fig.text(.31,.065,'◆  160 ms de CPU',fontweight='bold',color=RUST)
    fig.text(.55,.065,'Se reajustó la tasa en cada presupuesto.',color=GREY)
    export(fig,out,'presupuesto')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=Path('replica'))
    cli.add_argument('--fig',type=Path)
    args=cli.parse_args()
    out=args.fig or args.out/'figuras'
    out.mkdir(parents=True,exist_ok=True)
    avg,delta=summary(args.out)
    mechanism(args.out,out)
    paired_graph(delta,out)
    budget_graph(avg,out)
