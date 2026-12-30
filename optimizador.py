"""Momento proyectado para vectores NumPy. V4.1 global y V4.4 por bloques."""
import numpy as np


def coeficiente(g, v):
    """Parte negativa de la proyección de v sobre g. Gradiente nulo da cero."""
    gg = float(g @ g)
    return min(0.0, float(v @ g) / gg) if gg > 0 else 0.0


def direccion(g, v, bloques, mu=0.9):
    """Devuelve dirección y memoria. Los bloques son slices contiguos disjuntos."""
    siguiente = mu * v + g
    d = g + mu * siguiente
    for sl in bloques:
        c = coeficiente(g[sl], v[sl])
        if c < 0:
            d[sl] -= (mu * mu * c) * g[sl]
    return d, siguiente


class MomentoProyectado:
    """Un estado por entrenamiento. Los cortes son índices interiores del vector."""
    def __init__(self, cortes=(), mu=0.9, wd=0.01):
        if not (0 <= mu < 1 and np.isfinite(wd) and wd >= 0):
            raise ValueError("Se requiere 0 <= mu < 1 y wd finito no negativo")
        self.cortes = tuple(cortes)
        if any(not isinstance(i, (int, np.integer)) or i <= 0 for i in self.cortes):
            raise ValueError("Los cortes deben ser enteros positivos")
        if tuple(sorted(set(self.cortes))) != self.cortes:
            raise ValueError("Los cortes deben ser estrictamente crecientes")
        self.mu, self.wd = mu, wd
        self.reset()

    def reset(self):
        self.velocity = None
        self.bloques = None

    def step(self, theta, grad, lr):
        """No altera theta ni grad. Conserva el momento original sin proyectar."""
        if theta.ndim != 1 or grad.shape != theta.shape or not theta.size:
            raise ValueError("Se esperan dos vectores planos de igual tamaño")
        if theta.dtype not in (np.float32, np.float64) or grad.dtype != theta.dtype:
            raise TypeError("Ambos vectores deben tener el mismo tipo float32 o float64")
        if not np.isfinite(lr) or lr < 0:
            raise ValueError("La tasa debe ser finita y no negativa")
        if self.velocity is None:
            if self.cortes and self.cortes[-1] >= theta.size:
                raise ValueError("Corte fuera del vector")
            limites = (0, *self.cortes, theta.size)
            self.bloques = tuple(slice(a, b) for a, b in zip(limites, limites[1:]))
            self.velocity = np.zeros_like(theta)
        if self.velocity.shape != theta.shape or self.velocity.dtype != theta.dtype:
            raise ValueError("Se modificó la forma o el tipo de los parámetros")
        d, self.velocity = direccion(grad, self.velocity, self.bloques, self.mu)
        return (1 - lr * self.wd) * theta - lr * d
