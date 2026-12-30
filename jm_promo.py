"""JM-ProMo, proyección del momento por bloques y selección temporal."""
import numpy as np
from optimizador import MomentoProyectado, coeficiente


def componentes(g, v, bloques, mu):
    """Comparación en un mismo estado, antes del decaimiento."""
    memoria = mu * v + g
    base = g + mu * memoria
    global_ = base - (mu**2 * coeficiente(g, v)) * g
    local = base.copy()
    for sl in bloques:
        c = coeficiente(g[sl], v[sl])
        if c < 0:
            local[sl] -= (mu**2 * c) * g[sl]
    ng, nl = np.linalg.norm(global_), np.linalg.norm(local)
    if not (ng and nl):
        return global_, global_.copy(), local.copy(), memoria
    return global_, local * (ng / nl), global_ * (nl / ng), memoria


class JMProMo:
    """Un objeto por modelo. Usar cortes entre capas, incluido el sesgo en cada capa."""
    modos = ('V5.0', 'V5.1', 'Escala', 'Alterno')

    def __init__(self, cortes, modo='V5.1', mu=0.9, wd=0.01, retencion=0.9):
        if modo not in self.modos or not 0 <= retencion < 1:
            raise ValueError('Modo o retención inválidos')
        self.modo = modo
        self.cortes = MomentoProyectado(cortes, mu, wd).cortes
        self.mu, self.wd, self.retencion = mu, wd, retencion
        self.reset()

    def reset(self):
        self.velocity = self.pendiente = None
        self.score = 0.
        self.oportunidades = self.locales = self.observaciones = 0

    def step(self, theta, grad, lr):
        if (theta.ndim != 1 or not theta.size or theta.shape != grad.shape or
                not np.isfinite(lr) or lr < 0):
            raise ValueError('Se requieren vectores planos iguales y tasa finita no negativa')
        if theta.dtype not in (np.float32, np.float64) or theta.dtype != grad.dtype:
            raise TypeError('Usar dos vectores del mismo tipo float32 o float64')
        if self.velocity is None:
            if self.cortes and self.cortes[-1] >= theta.size:
                raise ValueError('Corte fuera del vector')
            limites = (0, *self.cortes, theta.size)
            self.bloques = tuple(slice(i, j) for i, j in zip(limites, limites[1:]))
            self.velocity = np.zeros_like(theta)
        if self.velocity.shape != theta.shape or self.velocity.dtype != theta.dtype:
            raise ValueError('Los parámetros cambiaron de forma o tipo')
        # La señal corresponde exclusivamente a la oportunidad del paso anterior.
        if self.pendiente is not None:
            norm = np.linalg.norm(grad)
            if norm > 0:
                signal = float(grad @ self.pendiente / norm)
                self.score += (1 - self.retencion) * (signal - self.score)
                self.observaciones += 1
            self.pendiente = None

        a, b, escala, self.velocity = componentes(grad, self.velocity, self.bloques, self.mu)
        if self.modo == 'Escala':
            d = escala
        elif self.modo == 'V5.0':
            d = b
        else:
            d = a
            diff = b - a
            size = np.linalg.norm(diff)
            if size > 32 * np.finfo(theta.dtype).eps * np.linalg.norm(a):
                self.oportunidades += 1
                elegir = self.score > 0 if self.modo == 'V5.1' else self.oportunidades % 2 == 1
                if elegir:
                    d = b
                    self.locales += 1
                if self.modo == 'V5.1' and lr > 0:
                    self.pendiente = diff / size
        return (1 - self.wd * lr) * theta - lr * d
