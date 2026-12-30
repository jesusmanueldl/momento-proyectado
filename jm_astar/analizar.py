"""Verifica datos, resume los pares y regenera la figura sin reentrenar."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JM='JM-ProMo A*'
KEY=['task','fold','method']


def leer(folder,mode):
    d=pd.read_csv(folder/(mode+'.csv.gz'),float_precision='round_trip')
    n=30 if mode=='steps' else 15
    assert len(d)==n*19 and np.isfinite(d[['acc','ce','cpu_ms']]).all().all()
    val=d[d.phase=='val']
    test=d[d.phase=='test'].copy()
    assert len(val)==14*n and len(test)==5*n
    assert not val.duplicated(KEY+['lr','seed']).any()
    assert not test.duplicated(KEY+['seed']).any()
    assert set(test.seed)==set(range(820,825)) and set(val.seed)=={810,811}
    assert (test.groupby(KEY).size()==5).all() and (val.groupby(KEY).size()==14).all()
    rates=val.groupby(KEY+['lr']).ce.mean().reset_index()
    assert (rates.groupby(KEY).size()==7).all()
    best=rates.loc[rates.groupby(KEY).ce.idxmin(),KEY+['lr']]
    assert len(test.merge(best,on=KEY+['lr'],validate='many_to_one'))==len(test)
    if mode=='steps':
        assert (test.steps==240).all()
        assert (test.loc[test.method==JM,'decisions']==12).all()
    else:
        assert (test.cpu_ms>=160).all()
    return test.assign(budget=mode)


def tablas(folder):
    fixed=leer(folder,'steps')
    clock=leer(folder,'cpu')
    extra=pd.read_csv(folder/'replica.csv.gz').assign(budget='replica',task='Digits-CNN',steps=240)
    assert len(extra)==200 and set(extra.seed)==set(range(830,840))
    assert not extra.duplicated(KEY+['seed']).any()
    for (fold,method),group in extra.groupby(['fold','method']):
        source='AdamW' if method=='AdamW' else JM
        rates=fixed[(fixed.task=='Digits-CNN')&(fixed.fold==fold)&(fixed.method==source)].lr.unique()
        assert len(group)==10 and len(rates)==1 and (group.lr==rates[0]).all()
    data=pd.concat([fixed,clock,extra],ignore_index=True)
    avg=data.groupby(['budget','task','method']).agg(n=('seed','size'),acc=('acc','mean'),
                ce=('ce','mean'),steps=('steps','mean'),cpu_ms=('cpu_ms','mean'))
    avg.to_csv(folder/'resumen.csv')
    diffs=[]
    for (budget,task),part in data.groupby(['budget','task']):
        grouped=part.groupby(['method','fold'])[['acc','ce']].mean()
        for ref in part.method.unique():
            if ref==JM:
                continue
            values=grouped.loc[JM]-grouped.loc[ref]
            assert len(values)==5 and not values.isna().any().any()
            diffs.append(values.assign(budget=budget,task=task,reference=ref))
    paired=pd.concat(diffs).reset_index()
    paired['pp']=100*paired.pop('acc')
    paired.to_csv(folder/'pliegues.csv',index=False)
    results=paired.groupby(['budget','task','reference']).agg(pp=('pp','mean'),
            delta_ce=('ce','mean'),wins=('pp',lambda x:(x>1.e-10).sum()),
            lo=('pp','min'),hi=('pp','max'))
    results['pasa']=(results.wins>=4)&(results.pp>=.20-1.e-12)&(results.delta_ce<=0)
    results.to_csv(folder/'contrastes.csv')
    routes=pd.read_csv(folder/'rutas.csv.gz')
    keys=['task','fold','seed']
    assert len(routes)==600 and not routes.duplicated(keys+['step']).any()
    assert (routes.error.abs()<1.e-9).all()
    assert routes.expanded.between(1,3).all() and (routes.complete<=3*routes.expanded).all()
    stats=routes.groupby(keys)[['expanded','complete']].sum().sort_index()
    assert stats.equals(fixed[fixed.method==JM].set_index(keys)[['expanded','complete']].sort_index())
    metrics=[]
    for task,sub in [('Digits-CNN',routes[routes.task=='Digits-CNN']),
                     ('Digits-MLP',routes[routes.task=='Digits-MLP']),('Total',routes)]:
        n=len(sub)
        metrics.append(dict(task=task,n=n,gradients=sub.expanded.sum(),max_gradients=3*n,
            full=sub.complete.sum(),max_full=9*n,first_only=(sub.expanded==1).sum(),
            changed_first=(sub['first']!=sub.greedy).sum(),changed_second=(sub.second!=0).sum(),
            different_from_sum=(sub['first']!=sub.sum_first).sum(),
            time_ratio=(sub.pruned_us/sub.full_us).median()))
    pd.DataFrame(metrics).to_csv(folder/'poda.csv',index=False)
    print(avg.round(6).to_string())
    print(results.round(6).to_string())
    print(pd.DataFrame(metrics).to_string(index=False))
    return paired,metrics[-1]


def figura(folder,paired,audit):
    ink='#102C43'
    green='#007464'
    blue='#476B89'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'xtick.color':blue,'ytick.color':ink})
    fig,(ax,bar)=plt.subplots(2,1,figsize=(10,6.7),gridspec_kw={'height_ratios':[2,1]})
    fig.subplots_adjust(left=.25,right=.90,top=.80,bottom=.085,hspace=.80)
    fig.text(.04,.93,'JM-ProMo A* frente a AdamW',fontsize=19,weight='bold')
    fig.text(.04,.875,'Diferencia de exactitud en puntos porcentuales. Cada círculo es un pliegue y el rombo es la media.',color=blue)
    groups=[('cpu','Digits-CNN'),('steps','Digits-CNN'),('steps','Digits-MLP'),('replica','Digits-CNN')]
    ax.axvline(0,color=ink,lw=1)
    ax.axvline(.2,color=green,lw=1,ls='--')
    for i,(budget,task) in enumerate(groups):
        x=paired[(paired.budget==budget)&(paired.task==task)&(paired.reference=='AdamW')].pp.to_numpy()
        ax.plot([x.min(),x.max()],[i,i],lw=1.4,color='#BACBD4')
        ax.scatter(x,i+np.linspace(-.13,.13,5),s=43,color=blue,edgecolors='white',zorder=3)
        ax.scatter(x.mean(),i,marker='D',s=110,color=green,edgecolors='white',zorder=4)
        ax.text(1.02,i,f'{x.mean():+.3f}',transform=ax.get_yaxis_transform(),va='center',weight='bold')
    ax.set_ylim(3.53,-.51)
    ax.margins(x=.065)
    ax.set_yticks(range(4),['CNN · 160 ms','CNN · 240 pasos','MLP · 240 pasos','CNN · réplica a 240 pasos'])
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#E8EEF2')
    ax.set_axisbelow(True)
    fig.text(.04,.40,'El umbral de +0.20 pp (línea discontinua) también exige ganar 4 de 5 pliegues y no elevar la pérdida media.',fontsize=9,color=blue)
    fig.text(.04,.31,'Trabajo evitado en las 600 búsquedas a pasos fijos',fontsize=14,weight='bold')
    for y,(k,n) in enumerate([('full','max_full'),('gradients','max_gradients')]):
        skipped=audit[n]-audit[k]
        value=100*skipped/audit[n]
        bar.barh(y,100,color='#E6EDF1',height=.62)
        bar.barh(y,value,color=green,height=.62)
        bar.text(value-2,y,f'{skipped:,} de {audit[n]:,}',ha='right',va='center',color='white',weight='bold')
        bar.text(102,y,f'{value:.1f} %',va='center',weight='bold')
    bar.set_xlim(0,100)
    bar.set_yticks([1,0],['Gradientes del 2.º paso','Rutas completas'])
    bar.set_xticks([])
    bar.tick_params(length=0,pad=7)
    fig.text(.04,.027,'La referencia de poda es enumerar las nueve rutas con el mismo objetivo. Los porcentajes no miden el tiempo total.',fontsize=9,color=blue)
    fig.savefig(folder/'comparacion.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('replica/astar'))
    folder=p.parse_args().out
    figura(folder,*tablas(folder))
