"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Ejecución local de la búsqueda y comparación con los resultados de AM.
"""

import json
from pathlib import Path
from time import perf_counter

from emse_ml.busqueda import buscar_hiperparametros, resumir_busqueda
from emse_ml.depuracion import cargar_preguntas, depurar_encuesta
from emse_ml.division import dividir_datos


# F1 medio a 0,50, redondeado como en la tabla original de AM.
REFERENCIA = {
    "C01": 0.5084, "C02": 0.5762, "C03": 0.5088, "C04": 0.5755,
    "C05": 0.5090, "C06": 0.5755, "C07": 0.4650, "C08": 0.4344,
    "C09": 0.5276, "C10": 0.5304, "C11": 0.3360, "C12": 0.5780,
    "C13": 0.4942, "C14": 0.5747, "C15": 0.5008, "C16": 0.5773,
}


def mostrar_avance(fila: dict) -> None:
    print(
        f"Pliegue {fila['Particion']}/5 | {fila['Configuracion']} | "
        f"{fila['Modelo']} | F1 {fila['F1']:.4f} | "
        f"{fila['Tiempo_ajuste_s']:.2f} s",
        flush=True,
    )


def main() -> None:
    """Evalúa TRAIN y guarda las métricas y puntajes para elegir el umbral."""
    inicio = perf_counter()
    salida = Path("/resultados")
    if not salida.is_dir():
        raise RuntimeError("Monta un directorio de salida en /resultados.")
    df = cargar_preguntas("datos/EMSE_DatosAbiertos.csv")
    X, y = depurar_encuesta(df)
    X_train, _, y_train, _ = dividir_datos(X, y)
    if X_train.shape != (44060, 69) or y_train.sum() != 9480:
        raise ValueError("Revisar la partición de EMSE antes de entrenar.")
    del df, X, y, _

    resultados, oof = buscar_hiperparametros(X_train, y_train, mostrar_avance)
    resumen = resumir_busqueda(resultados)
    if len(resultados) != 80 or set(resumen["Configuracion"]) != set(REFERENCIA):
        raise ValueError("La búsqueda no contiene los 80 ajustes esperados.")

    # Los valores históricos son solo una comparación, no intervienen en el ranking.
    resumen["F1_AM"] = resumen["Configuracion"].map(REFERENCIA)
    resumen["Diferencia"] = resumen["F1_CV"] - resumen["F1_AM"]
    for tabla in (resultados, resumen):
        tabla["Parametros"] = tabla["Parametros"].map(
            lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True)
        )

    resultados.to_csv(salida / "metricas_pliegues.csv", index=False)
    resumen.to_csv(salida / "resumen.csv", index=False)
    oof.to_csv(salida / "puntajes_oof.csv", index_label="Indice")

    columnas = ["Configuracion", "Modelo", "F1_CV", "F1_AM", "Diferencia", "ROC_AUC"]
    print("\nResumen a umbral 0,50")
    print(resumen[columnas].round(6).to_string(index=False))
    print("Columnas por pliegue:", resultados.groupby("Particion")["Columnas"].first().tolist())
    print("Registros OOF:", len(oof), "| Ajustes:", len(resultados))
    print("Diferencias al redondear a 4 decimales:",
          int(resumen["F1_CV"].round(4).ne(resumen["F1_AM"]).sum()))
    print(f"Tiempo total: {perf_counter() - inicio:.1f} s")


if __name__ == "__main__":
    main()
