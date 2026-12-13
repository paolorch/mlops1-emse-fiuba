"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Validación cruzada, puntajes fuera de pliegue y comparación de clasificadores.
"""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .modelos import crear_modelo, generar_configuraciones
from .preparacion import ajustar_preparacion, aplicar_preparacion


def calcular_metricas(y_real: pd.Series, puntaje: np.ndarray) -> dict[str, float]:
    """Evalúa la clase positiva con el umbral inicial de 0,50."""
    prediccion = puntaje >= 0.5
    return {
        "Accuracy": accuracy_score(y_real, prediccion),
        "Balanced_accuracy": balanced_accuracy_score(y_real, prediccion),
        "Precision": precision_score(y_real, prediccion, zero_division=0),
        "Recall": recall_score(y_real, prediccion, zero_division=0),
        "F1": f1_score(y_real, prediccion, zero_division=0),
        "ROC_AUC": roc_auc_score(y_real, puntaje),
    }


def _evaluar(
    codigo: str,
    X_ajuste: pd.DataFrame,
    y_ajuste: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[np.ndarray, dict]:
    modelo = crear_modelo(codigo, y_ajuste)
    inicio = perf_counter()
    modelo.fit(X_ajuste, y_ajuste)
    tiempo = perf_counter() - inicio

    positiva = np.flatnonzero(modelo.classes_ == 1).item()
    train = modelo.predict_proba(X_ajuste)[:, positiva]
    valid = modelo.predict_proba(X_valid)[:, positiva]
    metricas = calcular_metricas(y_valid, valid)
    metricas["F1_TRAIN"] = f1_score(y_ajuste, train >= 0.5, zero_division=0)
    metricas["Tiempo_ajuste_s"] = tiempo
    if hasattr(modelo, "scale_pos_weight"):
        metricas["Peso_positivo"] = modelo.scale_pos_weight
    return valid, metricas


def buscar_hiperparametros(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    informar: Callable[[dict], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalúa la grilla en cinco pliegues de TRAIN.

    Devuelve las métricas por ajuste y los puntajes OOF en el orden de TRAIN.
    La función opcional informar recibe una copia de cada resultado.
    """
    if not X_train.index.is_unique or not X_train.index.equals(y_train.index):
        raise ValueError("X e y requieren índices únicos y alineados.")
    if set(y_train.unique()) != {0, 1} or y_train.value_counts().min() < 5:
        raise ValueError("Se requieren al menos cinco registros de cada clase binaria.")

    grilla = generar_configuraciones()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    puntajes = np.full((len(y_train), len(grilla)), np.nan)
    pliegues = np.zeros(len(y_train), dtype=int)
    filas = []

    # Cada pliegue comparte su preparación entre todos los candidatos.
    for numero, (aj, val) in enumerate(cv.split(X_train, y_train), start=1):
        if pliegues[val].any():
            raise ValueError("Una observación se validó más de una vez.")
        pliegues[val] = numero
        train = X_train.iloc[aj]
        ajuste = ajustar_preparacion(train)
        A = aplicar_preparacion(train, ajuste).astype(np.float32)
        B = aplicar_preparacion(X_train.iloc[val], ajuste).astype(np.float32)
        ya, yv = y_train.iloc[aj], y_train.iloc[val]

        for j, (codigo, (nombre, parametros)) in enumerate(grilla.items()):
            pred, metricas = _evaluar(codigo, A, ya, B, yv)
            puntajes[val, j] = pred
            fila = {
                "Configuracion": codigo,
                "Modelo": nombre,
                "Parametros": parametros,
                "Particion": numero,
                "Columnas": A.shape[1],
                **metricas,
            }
            filas.append(fila)
            if informar is not None:
                informar({**fila, "Parametros": parametros.copy()})
        del A, B

    if (pliegues == 0).any() or not np.isfinite(puntajes).all():
        raise ValueError("Faltan predicciones OOF o hay valores no finitos.")
    if puntajes.min() < 0 or puntajes.max() > 1:
        raise ValueError("Los puntajes deben encontrarse entre 0 y 1.")

    oof = pd.DataFrame(puntajes, index=X_train.index, columns=list(grilla))
    oof.insert(0, "Particion", pliegues)
    oof.insert(0, "Objetivo", y_train)
    return pd.DataFrame(filas), oof


def resumir_busqueda(resultados: pd.DataFrame) -> pd.DataFrame:
    """Ordena por F1 medio de validación y calcula la brecha de ajuste."""
    grupos = resultados.groupby("Configuracion", sort=False)
    if any(sorted(g["Particion"]) != [1, 2, 3, 4, 5] for _, g in grupos):
        raise ValueError("Cada configuración debe tener cinco pliegues distintos.")
    resumen = grupos.agg(
        Modelo=("Modelo", "first"),
        Parametros=("Parametros", "first"),
        F1_TRAIN=("F1_TRAIN", "mean"),
        F1_CV=("F1", "mean"),
        Desvio_F1_CV=("F1", "std"),
        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        Accuracy=("Accuracy", "mean"),
        Balanced_accuracy=("Balanced_accuracy", "mean"),
        ROC_AUC=("ROC_AUC", "mean"),
        Tiempo_medio_s=("Tiempo_ajuste_s", "mean"),
    )
    resumen["Brecha_F1"] = resumen["F1_TRAIN"] - resumen["F1_CV"]
    return resumen.sort_values("F1_CV", ascending=False, kind="stable").reset_index()
