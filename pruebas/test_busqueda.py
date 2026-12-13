"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de validación cruzada, métricas y cobertura de TRAIN.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from emse_ml.busqueda import (
    buscar_hiperparametros,
    calcular_metricas,
    resumir_busqueda,
)
from emse_ml.modelos import generar_configuraciones
from emse_ml.preparacion import PREDICTORES, ajustar_preparacion


class TestBusqueda(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(42)
        # Índices discontinuos para distinguir posiciones de etiquetas de fila.
        indices = pd.Index(np.arange(100, 300, 2))
        cls.X = pd.DataFrame(
            rng.integers(1, 4, size=(100, len(PREDICTORES))),
            columns=PREDICTORES,
            index=indices,
        )
        cls.X["q4"] = rng.uniform(1.4, 1.9, 100)
        cls.X["q5"] = rng.uniform(40, 90, 100)
        cls.y = pd.Series([0, 0, 0, 1] * 25, index=indices)
        grilla = generar_configuraciones()
        muestra = {k: grilla[k] for k in ("C02", "C10")}
        cls.ajustes = []
        cls.avisos = []

        def registrar(train):
            cls.ajustes.append(train.index)
            return ajustar_preparacion(train)

        with (
            patch("emse_ml.busqueda.generar_configuraciones", return_value=muestra),
            patch("emse_ml.busqueda.ajustar_preparacion", side_effect=registrar),
        ):
            cls.filas, cls.oof = buscar_hiperparametros(cls.X, cls.y, cls.avisos.append)

    def test_metricas(self) -> None:
        resultado = calcular_metricas(pd.Series([0, 0, 1, 1]), np.array([0.1, 0.6, 0.5, 0.9]))
        self.assertAlmostEqual(resultado["F1"], 0.8)
        self.assertAlmostEqual(resultado["Precision"], 2 / 3)
        self.assertAlmostEqual(resultado["Recall"], 1)
        self.assertAlmostEqual(resultado["ROC_AUC"], 0.75)

    def test_preparacion_por_pliegue(self) -> None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.assertEqual(len(self.ajustes), 5)
        for i, (aj, val) in enumerate(cv.split(self.X, self.y)):
            pd.testing.assert_index_equal(self.ajustes[i], self.X.index[aj])
            self.assertTrue(self.oof["Particion"].iloc[val].eq(i + 1).all())

    def test_cobertura_oof(self) -> None:
        pd.testing.assert_index_equal(self.X.index, self.oof.index)
        pd.testing.assert_series_equal(self.oof["Objetivo"], self.y, check_names=False)
        valores = self.oof[["C02", "C10"]].to_numpy()
        self.assertTrue(((valores >= 0) & (valores <= 1)).all())
        self.assertEqual(len(self.avisos), 10)

    def test_puntajes_por_particion(self) -> None:
        for fila in self.filas.itertuples():
            grupo = self.oof[self.oof["Particion"] == fila.Particion]
            metricas = calcular_metricas(grupo["Objetivo"], grupo[fila.Configuracion].to_numpy())
            self.assertAlmostEqual(fila.F1, metricas["F1"])

    def test_resumen(self) -> None:
        resumen = resumir_busqueda(self.filas)
        self.assertTrue(resumen["F1_CV"].is_monotonic_decreasing)
        for fila in resumen.itertuples():
            valores = self.filas.loc[self.filas["Configuracion"] == fila.Configuracion, "F1"]
            self.assertAlmostEqual(fila.F1_CV, valores.mean())
            self.assertAlmostEqual(fila.Desvio_F1_CV, valores.std(ddof=1))
            self.assertAlmostEqual(fila.Brecha_F1, fila.F1_TRAIN - fila.F1_CV)

    def test_faltan_pliegues(self) -> None:
        with self.assertRaises(ValueError):
            resumir_busqueda(self.filas.iloc[1:])

    def test_indices_desalineados(self) -> None:
        with self.assertRaises(ValueError):
            buscar_hiperparametros(self.X, self.y.iloc[::-1])
