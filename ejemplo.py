"""Ejemplo determinista de dos capas con señales opuestas. Solo requiere NumPy."""
import numpy as np
from optimizador import MomentoProyectado


def demo():
    x = np.array([1., 1.])
    v = np.array([-4., 5.])
    for nombre, cortes in [('V4.1 global', ()), ('V4.4 por capa', (1,))]:
        opt = MomentoProyectado(cortes=cortes, wd=0.)
        # La primera llamada prepara el momento sin mover los pesos.
        opt.step(x, v, lr=0.)
        y = opt.step(x, x.copy(), lr=.1)
        print(nombre, 'pesos', y, 'pérdida por capa', .5*y**2, 'total', .5*(y@y))


if __name__ == '__main__':
    demo()
