"""Figura del diagnóstico escalar. Ejecutar después de auditar.py."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/'trayectorias.csv').open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
ink='#133349'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink})
fig=plt.figure(figsize=(11.5,5.3))
fig.text(.06,.90,'¿Cuánto queda de un peso inicial de 1?',size=20,weight='bold')
fig.text(.06,.825,'Simulación sin gradiente de datos  ·  21,090 actualizaciones  ·  La retención es distinta de la exactitud.',size=12)
a=fig.add_axes([.09,.205,.493,.514])
a.set(xlim=(0,30),ylim=(0,101),xticks=range(0,31,5),yticks=range(0,101,20))
a.set_xlabel('Época',size=11,labelpad=5)
a.set_ylabel('Peso restante (%)',size=11)
a.tick_params(length=0,labelsize=11,pad=7)
for sp in a.spines.values():
    sp.set_visible(False)
a.grid(axis='y',color='#dbe5ec')
for j,(key,wd,display,col,style) in enumerate([
    ('AdamW',.01,'AdamW','#295dbc','-'),
    ('JM A* factores congelados',.0005,'JM-ProMo A*','#00776a','-'),
    ('JM A* factores congelados',.005,'JM-ProMo A*','#8045ac','--'),
    ('Nesterov L2',.0005,'Nesterov L2','#b24c12',':')]):
    values=[mean(float(r['retencion_pct']) for r in rows if r['metodo']==key
                 and float(r['wd'])==wd and int(r['epoca'])==e) for e in range(31)]
    a.plot(range(31),values,label=display,color=col,ls=style,lw=2.9)
    y=.591-j*.102
    fig.text(.624,y,display,size=11.5,weight='bold',color=col)
    fig.text(.81,y,f'{wd:g}',size=11,ha='right')
    fig.text(.941,y,f'{values[-1]:.2f} %',size=12,weight='bold',ha='right',color=col)
for x,label,align in [(.624,'Método','left'),(.81,'WD','right'),(.941,'Retención','right')]:
    fig.text(x,.693,label,size=11,weight='bold',ha=align)
fig.text(.06,.045,'Para A* se reutilizan los factores originales de cada semilla y se promedian sus tres trayectorias. WD es el decaimiento.',size=10)
fig.savefig(root/'retencion.png',dpi=144,bbox_inches='tight')
