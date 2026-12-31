"""Tablas derivadas del estudio CIFAR-10. Sin dependencias de entrenamiento."""
import math
from statistics import mean


def tasa(base, i, total):
    """Calendario de entrenar.py en laboratorio.zip. Índice de paso desde cero."""
    warm = max(1, round(.05*total))
    if i < warm:
        return base*(i+1)/warm
    return base*(.01+.99*(1+math.cos(math.pi*(i-warm)/max(1,total-1-warm)))/2)


def derivar(curvas, decisiones, metodos, semillas, base, total):
    epocas = []
    for m in metodos:
        for e in range(1,31):
            grupo = [a for a in curvas if a['metodo']==m and int(a['epoca'])==e]
            assert sorted(int(a['semilla']) for a in grupo)==list(semillas)
            epocas.append(dict(metodo=m, epoca=e,
                               val_pct=mean(float(a['val_pct']) for a in grupo),
                               val_ce=mean(float(a['val_ce']) for a in grupo)))
    bloques = []
    for inicio in range(1,31,5):
        grupo = [a for a in decisiones if inicio <= int(a['epoca']) < inicio+5]
        n = len(grupo)
        def promedio(clave, desfase):
            return mean(tasa(base,int(a['paso'])-1+desfase,total)
                        * (float(a[clave]) if clave else 1) for a in grupo)
        def omision(clave, posibles):
            return 100*(1-sum(int(a[clave]) for a in grupo)/(posibles*n))
        fila = dict(inicio=inicio, fin=inicio+4, decisiones=n)
        for j in (1,2):
            for valor,sufijo in [(.5,'mitad'),(1,'igual'),(2,'doble')]:
                fila[f'paso{j}_{sufijo}'] = sum(float(a[f'a{j}'])==valor for a in grupo)
            fila[f'paso{j}_doble_pct'] = 100*fila[f'paso{j}_doble']/n
            fila[f'base{j}'] = promedio(None,j-1)
            fila[f'aplicada{j}'] = promedio(f'a{j}',j-1)
        fila['rutas_omitidas_pct'] = omision('completed',9)
        fila['gradientes_omitidos_pct'] = omision('expanded',3)
        bloques.append(fila)
    assert sum(a['decisiones'] for a in bloques)==len(decisiones)
    return epocas,bloques
