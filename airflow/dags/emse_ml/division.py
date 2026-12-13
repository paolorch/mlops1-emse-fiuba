"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

División estratificada del conjunto de datos de EMSE 2018.
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def dividir_datos(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide los datos en entrenamiento (80 %) y prueba (20 %).

    Args:
        X: Predictores originales sin transformar.
        y: Variable objetivo binaria.

    Returns:
        X_train, X_test, y_train, y_test.

    Raises:
        ValueError: Si los índices son incompatibles o están duplicados.
    """

    if not X.index.equals(y.index):
        raise ValueError(
            "Los índices de X e y deben coincidir en el mismo orden."
        )

    if not X.index.is_unique:
        raise ValueError(
            "Los índices de los registros deben ser únicos."
        )

    # Se conserva la partición utilizada en Aprendizaje de Máquina.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        shuffle=True,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test