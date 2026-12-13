"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Reproducción local de la selección y evaluación final de EMSE.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from emse_ml.depuracion import cargar_preguntas, depurar_encuesta
from emse_ml.division import dividir_datos
from emse_ml.seleccion import elegir_umbral, entrenar_final, evaluar


def main() -> None:
    """Verifica el experimento, fija la decisión y registra resultados locales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directorio", type=Path, default=Path("/resultados"))
    parser.add_argument("--csv", type=Path, default=Path("datos/EMSE_DatosAbiertos.csv"))
    args = parser.parse_args()
    raiz = args.directorio
    with args.csv.open("rb") as archivo:
        huella = sha256()
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            huella.update(bloque)
    if huella.hexdigest() != "04f146ebf70d9a28fdf36443e1772b51004e55df1881ba2bdeec2ef1bcc7c9b5":
        raise ValueError("El archivo EMSE difiere del CSV original.")

    X, y = depurar_encuesta(cargar_preguntas(args.csv))
    X_train, X_test, y_train, y_test = dividir_datos(X, y)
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
        "TEST": evaluar(recargado, X_test, y_test),
        "F1_siempre_no": float(f1_score(y_test, np.zeros(len(y_test)), zero_division=0)),
        "F1_heuristica_q22": float(f1_score(y_test, X_test["q22"].isin([4, 5]))),
    }
    texto = json.dumps(resultado, indent=2, allow_nan=False)
    (raiz / "evaluacion.json").write_text(texto + "\n", encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
