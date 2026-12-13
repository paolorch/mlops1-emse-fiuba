"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de carga y depuración del dataset EMSE 2018.
"""

import unittest

import pandas as pd

from emse_ml.depuracion import cargar_preguntas, depurar_encuesta


class TestDepuracion(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = cargar_preguntas("datos/EMSE_DatosAbiertos.csv")
        cls.X, cls.y = depurar_encuesta(cls.df)

    def test_carga_original(self) -> None:
        self.assertEqual(self.df.shape, (56981, 72))
        self.assertEqual(self.df["q24"].isna().sum(), 1353)

    def test_registros(self) -> None:
        df = self.df

        edades = df["q1"].between(3, 7) | df["q1"].isna()
        indices = df.index[edades & df["q24"].notna()]

        self.assertEqual(self.X.shape, (55076, 69))
        self.assertEqual(self.X["q1"].isna().sum(), 99)

        pd.testing.assert_index_equal(self.X.index, indices)
        pd.testing.assert_index_equal(self.y.index, indices)

    def test_objetivo(self) -> None:
        self.assertTrue(
            {"q24", "q25", "q26"}.isdisjoint(self.X.columns)
        )

        self.assertEqual(
            self.y.value_counts().to_dict(),
            {0: 43226, 1: 11850},
        )

        esperado = self.df.loc[self.y.index, "q24"].eq(1).astype(int)

        pd.testing.assert_series_equal(self.y, esperado)

    def test_q69(self) -> None:
        original = self.df.loc[self.X.index, "q69"]

        self.assertEqual(original.eq(6).sum(), 34)

        esperado = original.mask(original.eq(6), 1)

        pd.testing.assert_series_equal(self.X["q69"], esperado)

    def test_objetivo_invalido(self) -> None:
        caso = self.df.iloc[[0]].assign(q1=5, q24=3)

        with self.assertRaisesRegex(ValueError, "q24"):
            depurar_encuesta(caso)