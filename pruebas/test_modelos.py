"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de configuración e inicialización de clasificadores.
"""

import unittest
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from emse_ml.modelos import crear_modelo, generar_configuraciones


class TestModelos(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.configuraciones = generar_configuraciones()
        cls.y = pd.Series([0, 0, 0, 0, 1])

    def test_cantidad_configuraciones(self) -> None:
        self.assertEqual(len(self.configuraciones), 16)

        esperadas = [f"C{i:02d}" for i in range(1, 17)]

        self.assertEqual(
            list(self.configuraciones),
            esperadas,
        )

    def test_distribucion_modelos(self) -> None:
        cantidades = Counter(
            nombre for nombre, _ in self.configuraciones.values()
        )

        self.assertEqual(
            cantidades,
            {
                "Regresión logística": 6,
                "Árbol de decisión": 4,
                "Random Forest": 2,
                "XGBoost": 4,
            },
        )

    def test_regresion_logistica(self) -> None:
        modelo = crear_modelo("C02", self.y)

        self.assertIsInstance(modelo, LogisticRegression)
        self.assertEqual(modelo.C, 0.1)
        self.assertEqual(modelo.class_weight, "balanced")
        self.assertEqual(modelo.max_iter, 2000)

    def test_arbol_decision(self) -> None:
        modelo = crear_modelo("C10", self.y)

        self.assertIsInstance(modelo, DecisionTreeClassifier)
        self.assertEqual(modelo.max_depth, 8)
        self.assertEqual(modelo.min_samples_leaf, 20)
        self.assertEqual(modelo.class_weight, "balanced")

    def test_random_forest(self) -> None:
        modelo = crear_modelo("C12", self.y)

        self.assertIsInstance(modelo, RandomForestClassifier)
        self.assertEqual(modelo.n_estimators, 200)
        self.assertEqual(modelo.max_depth, 12)
        self.assertEqual(modelo.min_samples_leaf, 10)
        self.assertEqual(modelo.class_weight, "balanced")

    def test_xgboost(self) -> None:
        modelo = crear_modelo("C16", self.y)

        self.assertIsInstance(modelo, XGBClassifier)
        self.assertEqual(modelo.n_estimators, 200)
        self.assertEqual(modelo.max_depth, 3)
        self.assertEqual(modelo.learning_rate, 0.1)
        self.assertEqual(modelo.subsample, 0.8)
        self.assertEqual(modelo.colsample_bytree, 0.8)
        self.assertEqual(modelo.tree_method, "hist")
        self.assertEqual(modelo.scale_pos_weight, 4.0)

    def test_ponderacion_dinamica(self) -> None:
        y_particion = pd.Series([0, 0, 1, 1])

        modelo_a = crear_modelo("C16", self.y)
        modelo_b = crear_modelo("C16", y_particion)

        self.assertEqual(modelo_a.scale_pos_weight, 4.0)
        self.assertEqual(modelo_b.scale_pos_weight, 1.0)

    def test_xgboost_sin_ponderacion(self) -> None:
        modelo = crear_modelo("C15", self.y)

        self.assertEqual(modelo.scale_pos_weight, 1.0)

    def test_configuracion_invalida(self) -> None:
        with self.assertRaises(ValueError):
            crear_modelo("C99", self.y)

    def test_clase_ausente(self) -> None:
        with self.assertRaises(ValueError):
            crear_modelo("C16", pd.Series([0, 0, 0]))

    def test_independencia_modelos(self) -> None:
        modelo_a = crear_modelo("C02", self.y)
        modelo_b = crear_modelo("C02", self.y)

        self.assertIsNot(modelo_a, modelo_b)

    def test_entrenamiento_basico(self) -> None:
        # Datos sintéticos para comprobar las 16 configuraciones.
        X, y = make_classification(
            n_samples=300,
            n_features=8,
            weights=[0.8, 0.2],
            random_state=42,
        )

        y = pd.Series(y)

        for codigo in self.configuraciones:
            with self.subTest(configuracion=codigo):
                modelo = crear_modelo(codigo, y)
                modelo.fit(X, y)

                probabilidades = modelo.predict_proba(X)

                self.assertEqual(probabilidades.shape, (300, 2))
                self.assertTrue(np.isfinite(probabilidades).all())

                np.testing.assert_allclose(
                    probabilidades.sum(axis=1),
                    1.0,
                    atol=1e-6,
                )