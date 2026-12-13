"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de preparación de predictores y consistencia de inferencia.
"""

import unittest

import numpy as np
import pandas as pd

from emse_ml.depuracion import cargar_preguntas, depurar_encuesta
from emse_ml.division import dividir_datos
from emse_ml.preparacion import ajustar_preparacion, aplicar_preparacion


class TestPreparacion(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        df = cargar_preguntas("datos/EMSE_DatosAbiertos.csv")
        X, y = depurar_encuesta(df)

        cls.X_train, cls.X_test, _, _ = dividir_datos(X, y)

        cls.ajuste = ajustar_preparacion(cls.X_train)

        cls.train = aplicar_preparacion(cls.X_train, cls.ajuste)
        cls.test = aplicar_preparacion(cls.X_test, cls.ajuste)

    def test_medianas(self) -> None:
        self.assertAlmostEqual(self.ajuste.medianas["q4"], 1.64)
        self.assertAlmostEqual(self.ajuste.medianas["q5"], 58.0)

    def test_intervalos_estatura(self) -> None:
        esperados = [-np.inf, 1.4075, 1.6150, 1.8225, np.inf]

        np.testing.assert_allclose(
            self.ajuste.limites,
            esperados,
        )

    def test_dimensiones(self) -> None:
        self.assertEqual(self.train.shape, (44060, 449))
        self.assertEqual(self.test.shape, (11016, 449))

    def test_valores_finitos(self) -> None:
        self.assertTrue(np.isfinite(self.train.to_numpy()).all())
        self.assertTrue(np.isfinite(self.test.to_numpy()).all())

    def test_columnas(self) -> None:
        pd.testing.assert_index_equal(
            self.train.columns,
            self.test.columns,
        )

        self.assertEqual(
            self.train.columns[:2].tolist(),
            ["q4", "q5_log"],
        )

        self.assertTrue(self.train.columns.is_unique)

    def test_indices(self) -> None:
        pd.testing.assert_index_equal(
            self.train.index,
            self.X_train.index,
        )

        pd.testing.assert_index_equal(
            self.test.index,
            self.X_test.index,
        )

    def test_distribucion_estatura(self) -> None:
        columnas = [
            "q4_rango_1",
            "q4_rango_2",
            "q4_rango_3",
            "q4_rango_4",
        ]

        self.assertEqual(
            self.train[columnas].sum().tolist(),
            [224, 11179, 31705, 952],
        )

        self.assertEqual(
            self.test[columnas].sum().tolist(),
            [63, 2772, 7939, 242],
        )

    def test_estandarizacion(self) -> None:
        numericas = self.train[["q4", "q5_log"]]

        np.testing.assert_allclose(
            numericas.mean(),
            0,
            atol=1e-10,
        )

        np.testing.assert_allclose(
            numericas.std(ddof=0),
            1,
            atol=1e-10,
        )

    def test_inferencia_individual(self) -> None:
        # Una encuesta debe conservar su representación fuera del lote.
        for posicion in [0, 19, len(self.X_test) - 1]:
            with self.subTest(posicion=posicion):
                individual = aplicar_preparacion(
                    self.X_test.iloc[[posicion]],
                    self.ajuste,
                )

                pd.testing.assert_frame_equal(
                    individual,
                    self.test.iloc[[posicion]],
                    check_exact=True,
                )

    def test_predictor_faltante(self) -> None:
        incompleto = self.X_test.iloc[[0]].drop(columns=["q22"])

        with self.assertRaises(ValueError):
            aplicar_preparacion(incompleto, self.ajuste)

    def test_orden_de_entrada(self) -> None:
        encuesta = self.X_test.iloc[[0], ::-1]

        resultado = aplicar_preparacion(encuesta, self.ajuste)

        pd.testing.assert_frame_equal(
            resultado,
            self.test.iloc[[0]],
            check_exact=True,
        )