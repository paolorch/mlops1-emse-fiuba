"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Selección del umbral, calibración y evaluación del clasificador EMSE.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .modelos import crear_modelo, generar_configuraciones
from .preparacion import AjustePreparacion, ajustar_preparacion, aplicar_preparacion


UMBRALES = np.round(np.arange(0.05, 0.951, 0.01), 2)


def validar_oof(oof: pd.DataFrame, y_train: pd.Series) -> None:
    """Comprueba índices, etiquetas, pliegues y puntajes antes de elegir el corte."""
    if not y_train.index.is_unique or not oof.index.equals(y_train.index):
        raise ValueError("Los índices OOF no coinciden con TRAIN.")
    codigos = list(generar_configuraciones())
    if list(oof.columns) != ["Objetivo", "Particion", *codigos]:
        raise ValueError("El esquema OOF no coincide con las 16 configuraciones.")
    if not np.array_equal(oof["Objetivo"], y_train):
        raise ValueError("Las etiquetas OOF difieren de TRAIN.")
    if set(y_train.unique()) != {0, 1} or y_train.value_counts().min() < 5:
        raise ValueError("Se requieren cinco o más registros por clase.")
    valores = oof[codigos].to_numpy(dtype=float)
    if not np.isfinite(valores).all() or valores.min() < 0 or valores.max() > 1:
        raise ValueError("Hay puntajes OOF inválidos.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for numero, (_, val) in enumerate(cv.split(oof, y_train), 1):
        if not oof["Particion"].iloc[val].eq(numero).all():
            raise ValueError("La asignación de pliegues OOF cambió.")


def _f1_por_pliegue(y: np.ndarray, pred: np.ndarray, fold: np.ndarray) -> np.ndarray:
    tp = np.bincount(fold[y & pred], minlength=6)[1:]
    positivos = np.bincount(fold[y], minlength=6)[1:]
    predichos = np.bincount(fold[pred], minlength=6)[1:]
    return 2 * tp / (positivos + predichos)


def elegir_umbral(
    oof: pd.DataFrame, y_train: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clasifica a 0,50 y evalúa 91 cortes por cada familia finalista."""
    validar_oof(oof, y_train)
    y = y_train.to_numpy(dtype=bool)
    fold = oof["Particion"].to_numpy(dtype=int)
    filas = []
    for codigo, (nombre, _) in generar_configuraciones().items():
        pred = oof[codigo].to_numpy() >= 0.5
        f1 = _f1_por_pliegue(y, pred, fold)
        filas.append({"Configuracion": codigo, "Modelo": nombre, "F1_CV": f1.mean()})

    ranking = pd.DataFrame(filas).sort_values("F1_CV", ascending=False, kind="stable")
    mejores = ranking.drop_duplicates("Modelo")
    # En AM el árbol quedó fuera de la comparación de umbrales.
    candidatos = mejores[mejores["Modelo"] != "Árbol de decisión"]
    barrido = []
    for fila in candidatos.itertuples():
        scores = oof[fila.Configuracion].to_numpy()
        for umbral in UMBRALES:
            pred = scores >= umbral
            f1 = _f1_por_pliegue(y, pred, fold)
            tp = int((pred & y).sum())
            fp = int((pred & ~y).sum())
            fn = int((~pred & y).sum())
            barrido.append({
                "Configuracion": fila.Configuracion, "Modelo": fila.Modelo,
                "Umbral": float(umbral), "F1_CV": f1.mean(),
                "Desvio_F1_CV": f1.std(ddof=1), "Distancia_a_05": abs(umbral - 0.5),
                "F1_OOF": 2 * tp / (2 * tp + fp + fn),
                "Precision_OOF": tp / (tp + fp) if tp + fp else 0.0,
                "Recall_OOF": tp / (tp + fn), "FP": fp, "FN": fn, "TP": tp,
            })
    tabla = pd.DataFrame(barrido).sort_values(
        ["F1_CV", "Desvio_F1_CV", "Distancia_a_05"],
        ascending=[False, True, True], ignore_index=True,
    )
    return ranking.reset_index(drop=True), tabla


def _logit(puntajes: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(puntajes, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _positiva(modelo: ClassifierMixin, datos) -> np.ndarray:
    columna = np.flatnonzero(modelo.classes_ == 1).item()
    return modelo.predict_proba(datos)[:, columna].astype(float)


@dataclass
class ModeloEMSE:
    """Componentes necesarios para reproducir una predicción."""

    codigo: str
    ajuste: AjustePreparacion
    clasificador: ClassifierMixin
    calibrador: LogisticRegression
    umbral: float
    umbral_calibrado: float

    def predecir(self, datos: pd.DataFrame) -> pd.DataFrame:
        """Aplica la preparación y comprueba la equivalencia de los dos cortes."""
        matriz = aplicar_preparacion(datos, self.ajuste).astype(np.float32)
        bruto = _positiva(self.clasificador, matriz)
        prob = _positiva(self.calibrador, _logit(bruto))
        clase = prob >= self.umbral_calibrado
        if not np.array_equal(clase, bruto >= self.umbral):
            raise ValueError("La calibración modificó decisiones del clasificador.")
        return pd.DataFrame({
            "puntaje": bruto, "probabilidad": prob, "clase": clase.astype(int)
        }, index=datos.index)


def entrenar_final(
    X_train: pd.DataFrame, y_train: pd.Series, oof: pd.DataFrame,
    codigo: str, umbral: float,
) -> ModeloEMSE:
    """Entrena con TRAIN completo y ajusta el calibrador sobre predicciones OOF."""
    validar_oof(oof, y_train)
    if not X_train.index.equals(y_train.index):
        raise ValueError("Predictores y etiquetas desalineados.")
    if codigo not in generar_configuraciones() or not 0 < umbral < 1:
        raise ValueError("Configuración o umbral inválido.")
    ajuste = ajustar_preparacion(X_train)
    matriz = aplicar_preparacion(X_train, ajuste).astype(np.float32)
    clasificador = crear_modelo(codigo, y_train)
    clasificador.fit(matriz, y_train)

    calibrador = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    calibrador.fit(_logit(oof[codigo].to_numpy()), y_train)
    if calibrador.coef_[0, 0] <= 0:
        raise ValueError("La calibración no es creciente.")
    equivalente = float(_positiva(calibrador, _logit([umbral]))[0])
    return ModeloEMSE(codigo, ajuste, clasificador, calibrador, umbral, equivalente)


def evaluar(modelo: ModeloEMSE, X: pd.DataFrame, y: pd.Series) -> dict:
    """Evalúa una partición sin modificar el clasificador ni su umbral."""
    if not X.index.equals(y.index):
        raise ValueError("Los índices de evaluación no coinciden.")
    salida = modelo.predecir(X)
    pred, p, bruto = salida["clase"], salida["probabilidad"], salida["puntaje"]
    return {
        "Accuracy": float(accuracy_score(y, pred)),
        "Balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y, p)),
        "Brier_original": float(brier_score_loss(y, bruto)),
        "Brier_calibrado": float(brier_score_loss(y, p)),
        "Log_loss_original": float(log_loss(y, bruto)),
        "Log_loss_calibrado": float(log_loss(y, p)),
        "Matriz": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
