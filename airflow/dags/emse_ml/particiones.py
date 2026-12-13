"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.2.0

Generación de las particiones de EMSE previas al ajuste de los predictores.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .depuracion import cargar_preguntas, depurar_encuesta
from .division import dividir_datos


def generar_particiones(carpeta: Path) -> dict:
    preguntas = cargar_preguntas(str(carpeta / "EMSE_DatosAbiertos.csv"))
    X, y = depurar_encuesta(preguntas)
    X_train, X_test, y_train, y_test = dividir_datos(X, y)
    if not X_train.index.intersection(X_test.index).empty:
        raise ValueError("Hay registros compartidos entre TRAIN y TEST.")

    resumen = {}
    for nombre, datos, objetivo, filas, positivos in (
        ("train", X_train, y_train, 44060, 9480),
        ("test", X_test, y_test, 11016, 2370),
    ):
        if datos.shape != (filas, 69) or int(objetivo.sum()) != positivos:
            raise ValueError(f"Dimensiones o distribución inesperadas en {nombre}.")
        if not datos.index.equals(objetivo.index) or not datos.index.is_unique:
            raise ValueError(f"Índices inconsistentes en {nombre}.")
        if {"q24", "q25", "q26", "Objetivo"}.intersection(datos.columns):
            raise ValueError("Se detectaron columnas excluidas entre los predictores.")

        # El índice preserva la correspondencia con los puntajes OOF.
        tabla = datos.assign(Objetivo=objetivo)
        ruta = carpeta / f"{nombre}.csv.gz"
        tabla.to_csv(ruta, index_label="Indice", compression={"method": "gzip", "mtime": 0})
        lectura = pd.read_csv(ruta, index_col="Indice", float_precision="round_trip")
        if not tabla.astype("float64").equals(lectura.astype("float64")):
            raise ValueError(f"Error al recuperar la partición {nombre}.")
        resumen[nombre] = {"filas": len(datos), "positivos": int(objetivo.sum())}
    return resumen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path)
    carpeta = parser.parse_args().carpeta
    (carpeta / "particiones.json").write_text(
        json.dumps(generar_particiones(carpeta), indent=2), encoding="utf-8"
    )
