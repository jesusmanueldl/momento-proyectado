"""Regenera el informe tabular y los gráficos desde los datos publicados."""
from v5.estudio import argparse, np, Path, TAREAS, METODOS, ADAM, OTHER
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

keys=['task','fold','method']
seeds=keys+['seed']


def leer(out,modo):
    raw=pd.read_csv(out/(modo+'.csv.gz'),float_precision='round_trip')
    val=raw[raw.phase=='val']
    test=raw[raw.phase=='test']
    common=raw[raw.phase=='common']
    n=290 if modo=='steps' else 50
    assert len(val)==14*n and len(test)==5*n and len(common)==(875 if modo=='steps' else 0)
    assert len(raw)==len(val)+len(test)+len(common)
    assert np.isfinite(raw[['acc','ce','f1','cpu_s','steps','lr','score']]).all().all()
    assert not test.duplicated(seeds).any() and not val.duplicated(seeds+['lr']).any()
    assert set(val.seed)=={50,51} and set(test.seed)==set(range(210,215))
    assert (test.groupby(keys).size()==5).all()
    for (_,_,method),v in val.groupby(keys):
        assert set(v.lr)==set(ADAM if method=='AdamW' else OTHER) and len(v)==14
    rates=val.groupby(keys+['lr']).ce.mean().reset_index()
    rates=rates.loc[rates.groupby(keys).ce.idxmin()]
    winner=test.merge(rates,on=keys,suffixes=('','_val'),validate='many_to_one')
    assert len(winner)==len(test) and (winner.lr==winner.lr_val).all()
    if modo=='steps':
        assert (raw.steps==240).all()
        ref=test[test.method=='V4.1']
        check=common.merge(ref,on=['task','fold','seed'],suffixes=('','_ref'))
        assert len(check)==875 and (check.lr==check.lr_ref).all()
        same=common.merge(test,on=seeds+['lr'],suffixes=('','_main'))
        assert np.allclose(same.ce,same.ce_main)
        common=pd.concat([common,ref])
    else:
        assert (raw.cpu_s>=.16).all()
    return test,common


def contrast(data, series):
    fold=data.groupby(keys)[['acc','ce']].mean().unstack()
    details=[]
    for left,right in series:
        d=fold.xs(left,level=1,axis=1)-fold.xs(right,level=1,axis=1)
        d=d.dropna().reset_index()
        d['pair']=left+' vs '+right
        d['pp']=d.pop('acc')*100
        details.append(d)
    all_d=pd.concat(details,ignore_index=True)
    summary=all_d.groupby(['pair','task']).agg(pp=('pp','mean'),low=('pp','min'),
                 high=('pp','max'),wins=('pp',lambda x:(x>1.e-10).sum()),delta_ce=('ce','mean'))
    summary['pasa']=(summary.wins>=4)&(summary.pp>=.2-1e-12)&(summary.delta_ce<=0)
    return all_d,summary


def tablas(out):
    ruido=pd.read_csv(out/'ruido.csv.gz')
    assert len(ruido)==900 and not ruido.duplicated(['fold','draw','lr','seed','method']).any()
    assert (ruido.groupby(['lr','method']).size()==75).all()
    sens=ruido.groupby(['lr','method'])[['acc','ce']].mean()
    sens.to_csv(out/'sensibilidad.csv')
    print(sens)
    fixed,common=leer(out,'steps')
    timed,_=leer(out,'cpu')
    all_data=pd.concat([fixed,common,timed],keys=['steps','common','cpu'],names=['budget','id'])
    avg=all_data.groupby(['budget','task','method']).agg(
        acc=('acc','mean'),ce=('ce','mean'),f1=('f1','mean'),steps=('steps','mean'),
        cpu_ms=('cpu_s',lambda x:x.mean()*1000),n=('seed','size'))
    avg.to_csv(out/'resumen.csv')
    pairs=[('V5.1',m) for m in METODOS[:-1]]+[('V5.0','V4.1'),('Escala','V4.1'),
           ('V4.4','Escala'),('V4.4','V5.0'),('Astar','Inmediata'),('Astar','AdamW'),
           ('Inmediata','AdamW')]
    detail,comp=contrast(fixed,pairs)
    detail.to_csv(out/'pliegues.csv',index=False)
    _,rate=contrast(common,[(a,b) for a,b in pairs if a in set(common.method) and b in set(common.method)])
    _,clock=contrast(timed,pairs)
    pd.concat([comp,rate,clock],keys=['steps','common','cpu'],names=['budget']).to_csv(out/'contrastes.csv')
    diag=pd.concat([pd.read_csv(out/f'diagnostico_{task}.csv.gz') for task in TAREAS],ignore_index=True)
    jm=fixed.query("method=='V5.1'")
    actual=diag.groupby(['task','fold','seed']).choose.agg(['size','sum'])
    reported=jm.set_index(['task','fold','seed']).sort_index()
    assert not diag.duplicated(['task','fold','seed','step']).any()
    assert np.array_equal(actual.reindex(reported.index,fill_value=0).values,reported[['opportunities','local']].values)
    assert (diag.choose==(diag.score>0)).all()
    diag['wins_batch']=diag.delta_batch < -1.e-12
    diag['wins_probe']=diag.delta_probe < -1.e-12
    diag['align']=diag.alignment > 1.e-12
    diag['regret_global']=diag.choose*diag.delta_probe
    diag['regret_local']=(diag.choose-1)*diag.delta_probe
    metrics=['wins_batch','wins_probe','align','delta_probe','regret_global','regret_local']
    # Comparación posterior entre oportunidades cercanas de una misma corrida.
    diag['periodo']=diag.step//60
    paired=diag.groupby(['task','fold','seed','periodo','choose']).wins_probe.mean().unstack().dropna()
    paired['delta_pp']=100*(paired[1]-paired[0])
    grouped=paired.groupby('task').delta_pp.agg(['size','mean'])
    grouped.loc['Total']=[len(paired),paired.delta_pp.mean()]
    grouped.to_csv(out/'por_periodo.csv')
    sensitivity=[]
    for width in (30,60,120,240):
        group=diag.groupby(['task','fold','seed',diag.step//width,'choose']).wins_probe
        w=group.size().unstack().dropna()
        freq=group.mean().unstack().loc[w.index]
        diff=100*(freq[1]-freq[0])
        for minimum in (1,5):
            keep=w.min(axis=1)>=minimum
            weight=(w[0]*w[1]/(w[0]+w[1]))[keep]
            sensitivity.append(dict(width=width,minimum=minimum,groups=int(keep.sum()),
                observations=int(w[keep].sum().sum()),mean_pp=diff[keep].mean(),
                weighted_pp=np.average(diff[keep],weights=weight)))
    pd.DataFrame(sensitivity).to_csv(out/'ventanas.csv',index=False)
    assert diag.alignment.min()>=-1.e-10
    agg=pd.concat([diag,diag.assign(task='Total')]).groupby(['task','choose'])
    stats=agg[metrics].mean()
    stats['n']=agg.size()
    stats['median']=agg.delta_probe.median()
    stats.to_csv(out/'decisiones.csv')
    print('Pasos, exactitud %')
    print((avg.loc['steps'].acc.unstack()*100).round(3).to_string())
    print('CNN con reloj')
    print(avg.loc['cpu'].round(5).to_string())
    print(comp.loc['V5.1 vs V5.0'].round(5))
    print(stats.loc['Total'].to_string())
    return avg,detail,stats


def graficas(out,avg,detail,stats):
    ink,green,orange,gray='#112F46','#00766B','#BF4A23','#4A6777'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'xtick.color':gray,'ytick.color':ink,'axes.labelcolor':gray})
    tasks=['Digits-CNN','Digits-MLP','Ruido-MLP','Lunas-MLP','Sintetico-MLP','WDBC-MLP','Wine-MLP']
    labels=['Dígitos · CNN','Dígitos · MLP','Etiquetas con ruido','Dos lunas','Sintético','WDBC','Wine']
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
    fig.subplots_adjust(left=.20,right=.96,top=.73,bottom=.19,wspace=.20)
    fig.text(.03,.91,'JM-ProMo 5.1  ·  Efecto de la selección temporal',fontsize=17,weight='bold')
    fig.text(.03,.845,'Diferencia de exactitud en puntos porcentuales a 240 pasos. A la derecha de cero gana 5.1.',color=gray)
    for ax,ref in zip(axes,['V5.0','AdamW']):
        part=detail[detail.pair=='V5.1 vs '+ref]
        ax.axvline(0,color=gray,lw=1.1)
        for i,t in enumerate(tasks):
            x=part[part.task==t].pp.to_numpy()
            ax.plot([x.min(),x.max()],[i,i],lw=1.6,color='#A8B9C5')
            ax.scatter(x,i+np.linspace(-.14,.14,5),color='#8EA9B8',s=33,edgecolors='white',zorder=3)
            ax.scatter(x.mean(),i,marker='D',s=85,color=green if x.mean()>=0 else orange,
                       edgecolors='white',zorder=4)
        ax.set_title('5.1 frente a '+ref,color=ink,weight='bold',pad=11)
        ax.grid(axis='x',color='#DBE5ED')
        ax.set_yticks(range(7),labels)
        ax.tick_params(length=0,pad=7)
        ax.set_ylim(6.5,-.5)
        ax.locator_params(axis='x',nbins=5)
        ax.set_axisbelow(True)
    fig.text(.03,.05,'Círculos = pliegues de prueba. Rombo = media de los cinco pliegues. Las escalas horizontales difieren.',color=gray)
    fig.savefig(out/'pliegues.png',dpi=140)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5.1))
    fig.subplots_adjust(left=.225,right=.86,bottom=.21,top=.77)
    fig.text(.03,.91,'¿Cuándo acierta la señal temporal?',fontsize=16,weight='bold')
    fig.text(.03,.84,'Porcentaje de ocasiones en que la dirección por capa dejó menor pérdida en otro lote.',color=gray)
    for i,t in enumerate(tasks):
        values=100*stats.loc[t].wins_probe
        ax.plot(values,[i,i],lw=2,color='#BDC9CB')
        for j,c in enumerate([orange,green]):
            ax.scatter(values.loc[j],i,s=74,color=c,marker=['o','D'][j],edgecolors='white',zorder=3)
        ax.text(1.03,i,f'{values.loc[1]-values.loc[0]:+.1f} pp',transform=ax.get_yaxis_transform(),
                color=ink,va='center',weight='bold')
    ax.set_yticks(range(7),labels)
    ax.set_ylim(6.5,-.5)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#DBE5ED');ax.set_axisbelow(True)
    fig.text(.03,.05,'●  Eligió global',color=orange,weight='bold')
    fig.text(.27,.05,'◆  Eligió por capa',color=green,weight='bold')
    fig.text(.53,.05,'Diferencia descriptiva entre grupos de pasos.',color=gray)
    fig.savefig(out/'senal.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('replica/v5'))
    out=parser.parse_args().out
    graficas(out,*tablas(out))

