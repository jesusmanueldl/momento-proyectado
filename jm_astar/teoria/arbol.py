"""Búsqueda exacta en un árbol de pérdidas. El callback recibe índices desde cero."""
import heapq
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Resultado:
    coste: float
    ruta: tuple
    expansiones: int
    hojas: int
    consultas: int


def minimos(factors):
    """Índices cuyo factor es menor que todos los que lo preceden."""
    best = math.inf
    out = []
    for i, a in enumerate(factors):
        if not math.isfinite(a) or a < 0:
            raise ValueError("Se requieren factores no negativos finitos")
        if a < best:
            out.append(i)
            best = a
    if not out:
        raise ValueError("Malla vacía")
    return tuple(out)


def cota(g, peak, remaining):
    # Mismo orden de suma que en una hoja, incluso en coma flotante.
    for weight in remaining:
        g += weight * peak
    if not math.isfinite(g):
        raise ValueError("Desbordamiento del coste")
    return g


def buscar(perdida, anchos, pesos=None):
    """A* en árbol con cota de máximos acumulados y orden fijo de acciones.

    No presupone cuasiconvexidad. Una expansión es un prefijo cuya primera
    arista se consulta, incluida la raíz. Se permiten anchos distintos por nivel.
    """
    sizes = tuple(anchos)
    h = len(sizes)
    weights = tuple(pesos) if pesos is not None else (1,)*h
    if h < 1 or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Se requieren anchos enteros positivos")
    if len(weights) != h or any(not math.isfinite(v) or v <= 0 for v in weights):
        raise ValueError("Se requiere un peso positivo finito por nivel")
    heap = [((0, 0, (0,)*h), (), 0, 0)]
    winner = None
    expanded = leaves = calls = 0
    while heap:
        key, path, total, peak = heapq.heappop(heap)
        if winner is not None and key >= winner:
            break
        expanded += 1
        k = len(path)
        for j in range(sizes[k]):
            child = path+(j,)
            padded = child+(0,)*(h-k-1)
            if winner is not None and (key[0],key[1],padded) >= winner:
                break
            value = perdida(child)
            if not math.isfinite(value) or value < 0:
                raise ValueError("La pérdida debe ser finita y no negativa")
            calls += 1
            first = value if k==0 else key[1]
            high = max(peak,value)
            g = total+weights[k]*high
            rank = cota(g,high,weights[k+1:]), first, padded
            if k+1 == h:
                leaves += 1
                if winner is None or rank < winner:
                    winner = rank
            elif winner is None or rank < winner:
                heapq.heappush(heap,(rank,child,g,high))
    return Resultado(winner[0], winner[2], expanded, leaves, calls)
