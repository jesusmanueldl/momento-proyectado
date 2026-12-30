"""Compara las réplicas a pasos fijos con el estudio publicado, excluyendo tiempos."""
import argparse
from pathlib import Path
import pandas as pd


def verificar(base, replica):
    if base.resolve() == replica.resolve():
        raise ValueError("La réplica y los resultados de referencia deben ser distintos")
    for etapa in ("ajuste", "prueba"):
        archivo = etapa + "_steps.csv"
        tablas = []
        claves = ["task", "fold", "method", "seed", "lr"]
        for ruta in (base, replica):
            df = pd.read_csv(ruta / archivo).drop(columns=["cpu_s"])
            tablas.append(df.set_index(claves, verify_integrity=True).sort_index())
        pd.testing.assert_frame_equal(*tablas, check_exact=False, rtol=1e-9, atol=1e-11)
        print(archivo, len(tablas[0]), "corridas compatibles con la referencia")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("replica"))
    args = parser.parse_args()
    verificar(Path("resultados"), args.out)
