"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.2.0

Búsqueda de hiperparámetros sobre la partición de entrenamiento de EMSE.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .busqueda import buscar_hiperparametros, resumir_busqueda
from .modelos import generar_configuraciones
from .seleccion import validar_oof


def informar(fila: dict) -> None:
    print(
        f"Pliegue {fila['Particion']}/5 | {fila['Configuracion']} | "
        f"{fila['Modelo']} | F1 {fila['F1']:.4f}",
        flush=True,
    )


def ejecutar_busqueda(carpeta: Path) -> None:
    tabla = pd.read_csv(carpeta / "train.csv.gz", index_col="Indice", float_precision="round_trip")
    objetivo = tabla.pop("Objetivo")
    if tabla.shape != (44060, 69) or not tabla.index.is_unique or tabla.index.hasnans:
        raise ValueError("La estructura de TRAIN no coincide con EMSE 2018.")
    if objetivo.isna().any() or set(objetivo.unique()) != {0, 1} or objetivo.sum() != 9480:
        raise ValueError("Objetivo de entrenamiento incorrecto.")
    if {"q24", "q25", "q26"}.intersection(tabla.columns):
        raise ValueError("Hay variables excluidas entre los predictores.")

    detalle, oof = buscar_hiperparametros(tabla, objetivo, informar)
    resumen = resumir_busqueda(detalle)
    if len(detalle) != 80 or set(resumen["Configuracion"]) != set(generar_configuraciones()):
        raise ValueError("La búsqueda no cubre las 16 configuraciones y los 5 pliegues.")

    # Conservar la precisión de los puntajes al intercambiarlos entre tareas.
    ruta = carpeta / "puntajes_oof.csv"
    oof.to_csv(ruta, index_label="Indice")
    recuperados = pd.read_csv(ruta, index_col="Indice", float_precision="round_trip")
    validar_oof(recuperados, objetivo)
    pd.testing.assert_frame_equal(oof, recuperados, check_exact=True, check_dtype=False)

    for datos, archivo in ((detalle, "metricas_pliegues.csv"), (resumen, "resumen.csv")):
        datos["Parametros"] = datos["Parametros"].map(
            lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True)
        )
        datos.to_csv(carpeta / archivo, index=False)

    control = {
        "ajustes": len(detalle),
        "configuraciones": len(resumen),
        "registros_oof": len(oof),
        "columnas_por_pliegue": detalle.groupby("Particion")["Columnas"].first().tolist(),
        "mejor_a_050": resumen.iloc[0]["Configuracion"],
        "f1_cv_a_050": float(resumen.iloc[0]["F1_CV"]),
    }
    (carpeta / "busqueda.json").write_text(
        json.dumps(control, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path)
    ejecutar_busqueda(parser.parse_args().carpeta)
