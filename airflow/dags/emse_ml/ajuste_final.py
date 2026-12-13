"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.2.0

Selección, calibración y evaluación de EMSE en el worker de Airflow.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .seleccion import elegir_umbral, entrenar_final, evaluar


def leer(raiz: Path, nombre: str):
    datos = pd.read_csv(raiz / f"{nombre}.csv.gz", index_col="Indice", float_precision="round_trip")
    objetivo = datos.pop("Objetivo")
    filas, positivos = {"train": (44060, 9480), "test": (11016, 2370)}[nombre]
    if datos.shape != (filas, 69) or not datos.index.is_unique or datos.index.hasnans:
        raise ValueError(f"Partición inválida: {nombre}")
    if objetivo.isna().any() or set(objetivo) != {0, 1} or objetivo.sum() != positivos:
        raise ValueError(f"Objetivo inválido: {nombre}")
    return datos, objetivo


def entrenar(raiz: Path) -> None:
    X_train, y_train = leer(raiz, "train")
    oof = pd.read_csv(raiz / "puntajes_oof.csv", index_col="Indice", float_precision="round_trip")
    resumen = pd.read_csv(raiz / "resumen.csv", index_col="Configuracion")
    pliegues = pd.read_csv(raiz / "metricas_pliegues.csv")
    ranking, tabla = elegir_umbral(oof, y_train)
    codigos = list(ranking["Configuracion"])
    anterior = resumen.reindex(codigos)
    if len(resumen) != 16 or not np.allclose(
        ranking["F1_CV"], anterior["F1_CV"], rtol=0, atol=1e-12
    ):
        raise ValueError("El resumen y los puntajes OOF no concuerdan.")
    detalle = pliegues.pivot(index="Particion", columns="Configuracion", values="F1")
    if detalle.shape != (5, 16):
        raise ValueError("Se requieren 80 ajustes distintos.")
    for numero, grupo in oof.groupby("Particion"):
        for codigo in codigos:
            valor = f1_score(grupo["Objetivo"], grupo[codigo] >= 0.5, zero_division=0)
            if not np.isclose(valor, detalle.loc[numero, codigo], rtol=0, atol=1e-12):
                raise ValueError(f"F1 incompatible para {codigo}, pliegue {numero}.")
    print("80 ajustes verificados contra los puntajes OOF.")
    columnas = ["Configuracion", "Modelo", "Umbral", "F1_CV", "Desvio_F1_CV", "FP", "FN"]
    print(tabla.drop_duplicates("Modelo")[columnas].round(6).to_string(index=False))
    tabla.to_csv(raiz / "umbrales.csv", index=False)

    ganador = tabla.iloc[0]
    codigo = str(ganador["Configuracion"])
    corte = float(ganador["Umbral"])
    modelo = entrenar_final(X_train, y_train, oof, codigo, corte)
    # Verificar que la versión recargada conserva la misma inferencia.
    ruta = raiz / "modelo_emse.joblib"
    prueba = X_train.iloc[:8]
    antes = modelo.predecir(prueba)
    joblib.dump(modelo, ruta)
    recargado = joblib.load(ruta)
    pd.testing.assert_frame_equal(antes, recargado.predecir(prueba), check_exact=True)
    print("Modelo recargado y verificado.")

    resultado = {
        "Configuracion": codigo, "Umbral": corte,
        "Umbral_calibrado": recargado.umbral_calibrado,
        "F1_CV": float(ganador["F1_CV"]),
        "F1_OOF": float(ganador["F1_OOF"]),
        "F1_TRAIN": evaluar(recargado, X_train, y_train)["F1"],
        "sha256_modelo": sha256(ruta.read_bytes()).hexdigest(),
    }
    (raiz / "ajuste.json").write_text(json.dumps(resultado, indent=2, allow_nan=False), encoding="utf-8")


def evaluar_prueba(raiz: Path) -> None:
    resultado = json.loads((raiz / "ajuste.json").read_text(encoding="utf-8"))
    ruta = raiz / "modelo_emse.joblib"
    if sha256(ruta.read_bytes()).hexdigest() != resultado["sha256_modelo"]:
        raise ValueError("El modelo difiere del guardado durante el ajuste.")
    recargado = joblib.load(ruta)
    X_test, y_test = leer(raiz, "test")
    resultado.update({
        "TEST": evaluar(recargado, X_test, y_test),
        "F1_siempre_no": float(f1_score(y_test, np.zeros(len(y_test)), zero_division=0)),
        "F1_heuristica_q22": float(f1_score(y_test, X_test["q22"].isin([4, 5]))),
    })
    texto = json.dumps(resultado, indent=2, allow_nan=False)
    (raiz / "evaluacion.json").write_text(texto + "\n", encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etapa", choices=("entrenar", "evaluar"))
    parser.add_argument("carpeta", type=Path)
    args = parser.parse_args()
    if args.etapa == "entrenar":
        entrenar(args.carpeta)
    else:
        evaluar_prueba(args.carpeta)
