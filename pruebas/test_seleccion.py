"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de selección, integridad de los puntajes OOF y calibración.
"""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from emse_ml.modelos import generar_configuraciones
from emse_ml.preparacion import PREDICTORES
from emse_ml.seleccion import elegir_umbral, entrenar_final, validar_oof


class TestSeleccion(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(42)
        cls.y = pd.Series([0, 0, 0, 1] * 30, index=np.arange(120) * 2)
        cls.X = pd.DataFrame(
            rng.integers(1, 4, (120, 69)), index=cls.y.index, columns=PREDICTORES
        )
        cls.X["q4"] = rng.uniform(1.4, 1.9, 120)
        cls.X["q5"] = rng.uniform(45, 80, 120)
        cls.oof = pd.DataFrame({"Objetivo": cls.y, "Particion": 0})
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for i, (_, val) in enumerate(cv.split(cls.X, cls.y), 1):
            cls.oof.iloc[val, 1] = i
        for codigo in generar_configuraciones():
            cls.oof[codigo] = rng.random(120)
        # En este ejemplo gana logística con un corte diferente al histórico.
        cls.oof["C02"] = np.where(cls.y == 1, 0.8, 0.2)
        cls.ranking, cls.tabla = elegir_umbral(cls.oof, cls.y)

    def test_barrido(self) -> None:
        self.assertEqual(len(self.ranking), 16)
        self.assertEqual(len(self.tabla), 273)
        self.assertTrue(self.tabla.groupby("Modelo")["Umbral"].nunique().eq(91).all())
        self.assertNotIn("Árbol de decisión", self.tabla["Modelo"].values)

    def test_desempate_por_distancia(self) -> None:
        primera = self.tabla.iloc[0]
        self.assertEqual(primera.Configuracion, "C02")
        self.assertEqual(primera.Umbral, 0.5)

    def test_media_por_pliegue(self) -> None:
        for fila in self.tabla.iloc[::37].itertuples():
            valores = [
                f1_score(g["Objetivo"], g[fila.Configuracion] >= fila.Umbral)
                for _, g in self.oof.groupby("Particion")
            ]
            self.assertAlmostEqual(fila.F1_CV, np.mean(valores))
            self.assertAlmostEqual(fila.Desvio_F1_CV, np.std(valores, ddof=1))

    def test_indices(self) -> None:
        with self.assertRaisesRegex(ValueError, "índices"):
            validar_oof(self.oof.iloc[::-1], self.y)

    def test_particion_incorrecta(self) -> None:
        with self.assertRaisesRegex(ValueError, "pliegues"):
            validar_oof(self.oof.assign(Particion=1), self.y)

    def test_puntaje_invalido(self) -> None:
        with self.assertRaisesRegex(ValueError, "puntajes"):
            validar_oof(self.oof.assign(C01=np.nan), self.y)

    def test_calibracion_y_persistencia(self) -> None:
        oof = self.oof.copy()
        oof.loc[oof.index[:12], "C02"] = 1 - oof.iloc[:12]["C02"]
        modelo = entrenar_final(self.X, self.y, oof, "C02", 0.37)
        pred = modelo.predecir(self.X)
        np.testing.assert_array_equal(pred["clase"], pred["puntaje"] >= 0.37)
        with TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "modelo.joblib"
            joblib.dump(modelo, ruta)
            nuevo = joblib.load(ruta)
            pd.testing.assert_frame_equal(
                nuevo.predecir(self.X.iloc[[0]]), pred.iloc[[0]], atol=1e-12, rtol=1e-12
            )
