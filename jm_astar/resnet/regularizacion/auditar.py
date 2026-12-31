"""Contracción de un peso unitario sin gradiente de datos. Estudio original de 30 épocas."""
import csv
import gzip
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from series import tasa

N=30*703
MU=.9
SEEDS=(820,821,822)


def tasas(base, pares=()):
    lr=[tasa(base,t,N) for t in range(N)]
    for p in pares:
        k=int(p['paso'])-1
        for j in (0,1):
            f=float(p[f'a{j+1}'])
            assert f in (.5,1.,2.)
            lr[k+j]*=f
    return lr


def retencion(lr,wd,acoplado=False):
    x,v=1.,0.
    serie=[x]
    for k,a in enumerate(lr,1):
        if acoplado:
            g=wd*x
            v=MU*v+g
            x-=a*(g+MU*v)
        else:
            x*=1-a*wd
        if k%703==0:
            serie.append(x)
    return serie


def equivalente(lr,meta):
    lo,hi=0.,1.
    for _ in range(55):
        m=(lo+hi)/2
        if retencion(lr,m)[-1]>meta:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


def escenarios():
    with gzip.open(HERE.parent/'datos/decisiones.csv.gz','rt',encoding='utf-8-sig') as f:
        d=list(csv.DictReader(f))
    assert len(d)==3159
    yield 'Nesterov L2','base',.0005,True,tasas(.06)
    yield 'AdamW','base',.01,False,tasas(.0018)
    for s in ('base',*SEEDS):
        pares=[p for p in d if int(p['semilla'])==s]
        if s!='base':
            assert sorted(int(p['paso']) for p in pares)==[i+1 for i in range(0,N,20) if i%703<702]
        for wd in (.0005,.005):
            yield ('JM sin búsqueda' if s=='base' else 'JM A* factores congelados'),s,wd,False,tasas(.06,pares)


def verificar(modo,wd,lr,esperado):
    import torch
    torch.set_num_threads(1)
    p=torch.nn.Parameter(torch.ones(1,dtype=torch.float64))
    p.grad=torch.zeros_like(p)
    if modo=='Nesterov L2':
        o=torch.optim.SGD([p],lr=lr[0],momentum=MU,nesterov=True,weight_decay=wd)
    elif modo=='AdamW':
        o=torch.optim.AdamW([p],lr=lr[0],weight_decay=wd)
    else:
        sys.path.insert(0,str(HERE.parents[2]))
        from jm_astar.torch_opt import JMProMoAStar
        model=torch.nn.Linear(1,1,bias=False,dtype=torch.float64)
        p=model.weight
        p.data.fill_(1.)
        p.grad=torch.zeros_like(p)
        o=JMProMoAStar(model,lr=lr[0],momentum=MU,weight_decay=wd)
    for a in lr:
        o.param_groups[0]['lr']=a
        o.step()
    assert math.isclose(p.item(),esperado,rel_tol=1e-11), (p.item(),esperado)
    print('OK',modo,wd,p.item(),flush=True)


def guardar(nombre,filas):
    with (HERE/nombre).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(filas[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(filas)


def main():
    tabla,curvas=[],[]
    destino=retencion(tasas(.06),.0005,True)[-1]
    for m,s,wd,acoplado,lr in escenarios():
        curva=retencion(lr,wd,acoplado)
        meta=equivalente(lr,destino)
        assert math.isclose(retencion(lr,meta)[-1],destino,rel_tol=1e-10)
        fila=dict(metodo=m,semilla=s,wd=wd,suma_tasas=sum(lr),
                  retencion_pct=100*curva[-1],menos_log_retencion=-math.log(curva[-1]),
                  wd_desacoplado_para_misma_retencion=meta)
        tabla.append(fila)
        for e,x in enumerate(curva):
            curvas.append(dict(metodo=m,semilla=s,wd=wd,epoca=e,retencion_pct=100*x))
        if '--torch' in sys.argv:
            verificar(m,wd,lr,curva[-1])
    guardar('retencion.csv',tabla)
    guardar('trayectorias.csv',curvas)
    print((HERE/'retencion.csv').read_text(encoding='utf8'))


if __name__=='__main__':
    main()
