"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Preparación de predictores para entrenamiento e inferencia.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .depuracion import PREGUNTAS_EMSE


PREDICTORES = [
    q for q in PREGUNTAS_EMSE
    if q not in {"q24", "q25", "q26"}
]

NUMERICAS = ["q4", "q5_log"]

CATEGORICAS = [
    q for q in PREDICTORES
    if q not in ("q4", "q5")
] + ["q4_rango"]

@dataclass
class AjustePreparacion:
    """Parámetros aprendidos en una partición de entrenamiento."""

    medianas: pd.Series
    limites: np.ndarray
    encoder: OneHotEncoder
    scaler: StandardScaler

def _transformar(
    datos: pd.DataFrame,
    medianas: pd.Series,
    limites: np.ndarray,
) -> pd.DataFrame:
    """Imputa faltantes y transforma las variables originales."""

    if datos.columns.has_duplicates or set(datos.columns) != set(PREDICTORES):
        raise ValueError(
            "Se requieren los 69 predictores de EMSE sin duplicados."
        )

    tabla = datos[PREDICTORES].astype(float)

    tabla[["q4", "q5"]] = tabla[["q4", "q5"]].fillna(medianas)

    # Una encuesta recibida por la API puede traer el código original.
    tabla["q69"] = tabla["q69"].replace(6, 1)

    tabla["q5_log"] = np.log1p(tabla.pop("q5"))

    tabla["q4_rango"] = pd.cut(
        tabla["q4"],
        bins=limites,
        labels=False,
        include_lowest=True,
    ) + 1

    tabla[CATEGORICAS] = tabla[CATEGORICAS].fillna(0).astype(int)

    return tabla

def ajustar_preparacion(train: pd.DataFrame) -> AjustePreparacion:
    """
    Aprende los parámetros de preparación exclusivamente con TRAIN.

    Args:
        train: Predictores de la partición de entrenamiento.

    Returns:
        Medianas, intervalos, codificador y estandarizador ajustados.
    """

    medianas = train[["q4", "q5"]].median()

    if medianas.isna().any():
        raise ValueError(
            "Faltan datos para calcular la mediana de q4 o q5."
        )

    _, limites = pd.cut(
        train["q4"].fillna(medianas["q4"]),
        bins=4,
        labels=False,
        retbins=True,
        include_lowest=True,
    )

    # Admitir estaturas fuera de los extremos observados en TRAIN.
    limites[0], limites[-1] = -np.inf, np.inf

    tabla = _transformar(train, medianas, limites)

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    encoder.fit(tabla[CATEGORICAS])

    scaler = StandardScaler().fit(tabla[NUMERICAS])

    return AjustePreparacion(medianas, limites, encoder, scaler)

def aplicar_preparacion(
    datos: pd.DataFrame,
    ajuste: AjustePreparacion,
) -> pd.DataFrame:
    """
    Transforma los predictores utilizando los parámetros aprendidos.

    Args:
        datos: Predictores originales.
        ajuste: Parámetros obtenidos durante el entrenamiento.

    Returns:
        Matriz numérica preparada para el modelo.
    """

    tabla = _transformar(
        datos,
        ajuste.medianas,
        ajuste.limites,
    )

    numericas = ajuste.scaler.transform(tabla[NUMERICAS])
    categoricas = ajuste.encoder.transform(tabla[CATEGORICAS])

    columnas = (
        NUMERICAS
        + ajuste.encoder.get_feature_names_out().tolist()
    )

    return pd.DataFrame(
        np.column_stack([numericas, categoricas]),
        columns=columnas,
        index=datos.index,
    )
