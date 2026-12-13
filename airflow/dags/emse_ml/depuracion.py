"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Carga, validación y depuración del dataset EMSE Argentina 2018
para la construcción de los predictores y la variable objetivo.
"""

from pathlib import Path

import pandas as pd


# Identificadores originales del cuestionario EMSE 2018.
# La numeración de las preguntas disponibles es discontinua.
PREGUNTAS_EMSE = tuple(
    f"q{numero}"
    for numero in (
        1, 2, 3, 4, 5, 6,
        10,
        15, 16, 17, 18, 19,
        *range(22, 82),
    )
)


def cargar_preguntas(ruta: str | Path) -> pd.DataFrame:
    """
    Carga y valida las preguntas originales del cuestionario EMSE.

    Args:
        ruta: Ruta del archivo CSV original.

    Returns:
        DataFrame con las 72 preguntas originales, conservando
        sus índices, orden y valores faltantes.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ValueError: Si los registros o las columnas son inválidos.
    """

    # Se leen únicamente las preguntas originales del cuestionario.
    df = pd.read_csv(
        ruta,
        usecols=lambda col: (
            col.startswith("q") and not col.startswith("qn")
        ),
    )

    if df.empty:
        raise ValueError("El dataset EMSE no contiene registros.")

    # Se excluyen los indicadores derivados identificados por 'qn'.
    columnas_preguntas = [
        col for col in df.columns
        if col.startswith("q") and not col.startswith("qn")
    ]

    # Validación de los identificadores y del orden original.
    if tuple(columnas_preguntas) != PREGUNTAS_EMSE:

        faltantes = sorted(
            set(PREGUNTAS_EMSE) - set(columnas_preguntas)
        )

        adicionales = sorted(
            set(columnas_preguntas) - set(PREGUNTAS_EMSE)
        )

        if faltantes or adicionales:
            raise ValueError(
                f"Preguntas faltantes: {faltantes}. "
                f"Preguntas adicionales: {adicionales}."
            )

        raise ValueError(
            "El orden de las preguntas difiere del dataset original."
        )

    df_analisis = df[columnas_preguntas].copy()

    return df_analisis

def depurar_encuesta(
    df_analisis: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Depura las respuestas de EMSE y construye el conjunto supervisado.

    Args:
        df_analisis: DataFrame con las 72 preguntas originales.

    Returns:
        Tupla con los predictores X y la variable objetivo binaria y.
    """

    target = "q24"
    variables_excluir_target = ["q25", "q26"]

    # Se conservan los registros con edad faltante.
    fuera_de_rango = df_analisis["q1"].isin([1, 2, 8])

    df_modelo = (
        df_analisis.loc[~fuera_de_rango]
        .dropna(subset=[target])
        .copy()
    )

    if df_modelo.empty:
        raise ValueError(
            "No quedan registros después de la depuración."
        )

    if not df_modelo[target].isin([1, 2]).all():
        raise ValueError(
            "q24 contiene códigos distintos de 1 y 2."
        )

    # En q69 los códigos 1 y 6 representan la misma respuesta.
    df_modelo["q69"] = df_modelo["q69"].replace(6, 1)

    X = df_modelo.drop(columns=[target, *variables_excluir_target])

    y = df_modelo[target].map({1: 1, 2: 0}).astype(int)

    return X, y