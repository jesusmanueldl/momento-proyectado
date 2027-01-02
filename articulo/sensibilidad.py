"""Reproduce el panel 4b y el control de dos pasos de la tabla 1.

Desde el repositorio, ejecutar python articulo/sensibilidad.py
También acepta como argumento la ruta de coste.csv.gz. Solo usa la
biblioteca estándar y escribe CSV en la salida estándar.
"""
import csv
import gzip
import sys
from fractions import Fraction
from pathlib import Path

VALORES = ("0", "0.01", "0.05", "0.1", "0.25", "0.5", "0.75", "1")
CARPETA = Path(__file__).resolve().parent


def evaluar(fila, alfa):
    """Contrasta la poda con las nueve claves usando los decimales guardados."""
    indices = range(3)  # factores 1, 0.5 y 2
    x = [Fraction(fila[f"l1_{i}"]) for i in indices]
    y = [[Fraction(fila[f"l2_{i}_{j}"]) for j in indices] for i in indices]

    def clave(i, j):
        coste = x[i] + (1 - alfa) * max(x[i], y[i][j]) + alfa * y[i][j]
        return coste, x[i], i, j

    orden = sorted(indices, key=lambda i: (x[i], i))
    mejor = None
    ramas = rutas = 0
    for i in orden:
        cota = ((2 - alfa) * x[i], x[i], i)
        if mejor is not None and cota + (0,) >= mejor:
            break
        ramas += 1
        for j in indices:
            if mejor is not None and cota + (j,) >= mejor:
                break
            actual = clave(i, j)
            rutas += 1
            if mejor is None or actual < mejor:
                mejor = actual
    exhaustiva = min(clave(i, j) for i in indices for j in indices)
    if mejor != exhaustiva:
        raise ValueError("El ganador no coincide con la enumeración")
    i, j = mejor[-2:]
    if alfa == 0:
        esperado = tuple(int(fila[k]) for k in ("first", "second", "routes"))
        if (i, j, rutas) != esperado:
            raise ValueError("La reconstrucción difiere del registro original")
    return ramas, rutas, int(i != orden[0]), int(y[i][j] > min(y[i]))


def main():
    ruta = CARPETA.parent / "jm_astar/revision/datos/coste.csv.gz"
    if len(sys.argv) > 1:
        ruta = Path(sys.argv[1])
    elif not ruta.exists():
        ruta = CARPETA / "coste.csv.gz"
    with gzip.open(ruta, "rt", encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    n = len(filas)
    if n != 600 or len({(r["task"], r["fold"], r["seed"], r["step"]) for r in filas}) != n:
        raise ValueError("Se esperaban 600 estados diferentes")
    salida = csv.writer(sys.stdout, lineterminator="\n")
    salida.writerow(("alfa", "estados", "gradientes_2", "rutas", "cambia_primera",
                     "mejor_omitida", "gradientes_evitados_pct", "mejor_omitida_pct"))
    for valor in VALORES:
        resultados = (evaluar(fila, Fraction(valor)) for fila in filas)
        ramas, rutas, cambios, omitidas = map(sum, zip(*resultados))
        salida.writerow((valor, n, ramas, rutas, cambios, omitidas,
                         f"{100*(1-ramas/(3*n)):.4f}", f"{100*omitidas/n:.4f}"))


if __name__ == "__main__":
    main()
