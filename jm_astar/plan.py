"""Motor común de búsqueda para NumPy y PyTorch."""
from dataclasses import dataclass
import heapq
import math

FACTORES = (1., .5, 2.)


@dataclass(frozen=True)
class Decision:
    pesos: object
    momento: object
    i: int
    j: int
    coste: float
    inicial: int
    ramas: int
    rutas: int


def candidatos(p, v, grad, direccion, perdida, tasa, wd):
    d, v1 = direccion(grad, v)
    first = []
    for i, factor in enumerate(FACTORES):
        eta = tasa * factor
        w = (1 - eta * wd) * p - eta * d
        value = float(perdida(w))
        if not math.isfinite(value) or value < 0:
            raise ValueError("Las pérdidas deben ser finitas y no negativas")
        first.append((value, i, w))
    return first, v1


def buscar(p, v, grad, direccion, grad_siguiente, perdida, tasa, tasa2, wd=.01):
    """Devuelve los parámetros y la memoria *después* de las dos actualizaciones.

    direccion(g, v) devuelve (dirección, nueva memoria).
    grad_siguiente(w) usa siempre el mismo segundo lote.
    perdida(w) usa la misma sonda en todas las ramas. No mutar estado en callbacks.
    """
    if not all(math.isfinite(x) and x >= 0 for x in (tasa, tasa2, wd)):
        raise ValueError("Tasas y decaimiento deben ser finitos y no negativos")
    first, v1 = candidatos(p, v, grad, direccion, perdida, tasa, wd)
    # Clave lexicográfica tanto para los límites como para las rutas completas.
    cola = [(2*l1, l1, i, 0) for l1, i, _ in first]
    heapq.heapify(cola)
    inicial = cola[0][2]
    winner = None
    ramas = rutas = 0
    while cola:
        bound = heapq.heappop(cola)
        if winner is not None and bound >= winner:
            break
        _, l1, i, _ = bound
        w = first[i][2]
        d2, v2 = direccion(grad_siguiente(w), v1)
        ramas += 1
        for j, factor in enumerate(FACTORES):
            if winner is not None and (2*l1, l1, i, j) >= winner:
                break
            eta = factor * tasa2
            z = (1 - eta * wd) * w - eta * d2
            l2 = float(perdida(z))
            if not math.isfinite(l2) or l2 < 0:
                raise ValueError("Las pérdidas deben ser finitas y no negativas")
            rutas += 1
            key = (l1 + max(l1, l2), l1, i, j)
            if winner is None or key < winner:
                winner = key
                final, memoria = z, v2
    return Decision(final, memoria, winner[2], winner[3], winner[0], inicial, ramas, rutas)
