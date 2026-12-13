"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Definición de modelos y configuraciones de hiperparámetros.
"""

from typing import Any

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


GRILLAS = {
    "Regresión logística": {
        "C": [0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
    },
    "Árbol de decisión": {
        "max_depth": [4, 8],
        "min_samples_leaf": [20],
        "class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "max_depth": [12],
        "min_samples_leaf": [10],
        "class_weight": [None, "balanced"],
    },
    "XGBoost": {
        "max_depth": [2, 3],
        "scale_pos_weight": [1.0, "balanceado"],
    },
}


def generar_configuraciones() -> dict[str, tuple[str, dict[str, Any]]]:
    """
    Genera las combinaciones de hiperparámetros de los cuatro modelos.

    Returns:
        Configuraciones identificadas desde C01 hasta C16.
    """

    configuraciones = {}

    # Se conserva el orden de evaluación del experimento original.
    for nombre, grilla in GRILLAS.items():
        for parametros in ParameterGrid(grilla):
            codigo = f"C{len(configuraciones) + 1:02d}"
            configuraciones[codigo] = (nombre, parametros)

    return configuraciones


def crear_modelo(
    codigo: str,
    y_ajuste: pd.Series,
) -> ClassifierMixin:
    """
    Construye un clasificador con la configuración seleccionada.

    Args:
        codigo: Identificador de la configuración.
        y_ajuste: Etiquetas de la partición de entrenamiento.

    Returns:
        Clasificador sin entrenar.

    Raises:
        ValueError: Si la configuración es inválida o no se puede
            calcular la ponderación de clases.
    """

    configuraciones = generar_configuraciones()

    if codigo not in configuraciones:
        raise ValueError(f"Configuración desconocida: {codigo}")

    nombre, parametros = configuraciones[codigo]

    if nombre == "Regresión logística":
        return LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            **parametros,
        )

    if nombre == "Árbol de decisión":
        return DecisionTreeClassifier(
            criterion="gini",
            random_state=42,
            **parametros,
        )

    if nombre == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            random_state=42,
            n_jobs=2,
            **parametros,
        )

    if nombre != "XGBoost":
        raise ValueError(f"Modelo desconocido: {nombre}")

    # La ponderación se calcula exclusivamente con el ajuste actual.
    if parametros["scale_pos_weight"] == "balanceado":

        negativos = int(y_ajuste.eq(0).sum())
        positivos = int(y_ajuste.eq(1).sum())

        if not negativos or not positivos:
            raise ValueError("El ajuste requiere ambas clases.")

        parametros["scale_pos_weight"] = negativos / positivos

    return XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2,
        **parametros,
    )