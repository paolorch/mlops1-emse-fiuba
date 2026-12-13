"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.1.0

Pruebas de integridad y reproducibilidad de la división de datos.
"""

import unittest
from hashlib import sha256

import pandas as pd

from emse_ml.depuracion import cargar_preguntas, depurar_encuesta
from emse_ml.division import dividir_datos


class TestDivision(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        df = cargar_preguntas("datos/EMSE_DatosAbiertos.csv")
        cls.X, cls.y = depurar_encuesta(df)

        (
            cls.X_train,
            cls.X_test,
            cls.y_train,
            cls.y_test,
        ) = dividir_datos(cls.X, cls.y)

    def test_dimensiones(self) -> None:
        self.assertEqual(self.X_train.shape, (44060, 69))
        self.assertEqual(self.X_test.shape, (11016, 69))
        self.assertEqual(self.y_train.shape, (44060,))
        self.assertEqual(self.y_test.shape, (11016,))

    def test_estratificacion(self) -> None:
        self.assertEqual(
            self.y_train.value_counts().to_dict(),
            {0: 34580, 1: 9480},
        )

        self.assertEqual(
            self.y_test.value_counts().to_dict(),
            {0: 8646, 1: 2370},
        )

    def test_separacion(self) -> None:
        compartidos = self.X_train.index.intersection(
            self.X_test.index
        )

        self.assertTrue(compartidos.empty)

        indices = self.X_train.index.union(self.X_test.index)

        pd.testing.assert_index_equal(
            indices,
            self.X.index.sort_values(),
        )

    def test_correspondencia(self) -> None:
        pd.testing.assert_index_equal(
            self.X_train.index,
            self.y_train.index,
        )

        pd.testing.assert_index_equal(
            self.X_test.index,
            self.y_test.index,
        )

        pd.testing.assert_index_equal(
            self.X_train.columns,
            self.X_test.columns,
        )

    def test_reproducibilidad(self) -> None:
        # Se normaliza el formato de los índices antes de calcular el hash.
        indices_train = self.X_train.index.to_numpy(dtype="<i8")
        indices_test = self.X_test.index.to_numpy(dtype="<i8")

        hash_train = sha256(indices_train.tobytes()).hexdigest()
        hash_test = sha256(indices_test.tobytes()).hexdigest()

        self.assertEqual(
            hash_train,
            "244b3ef47e6653eba7f2c9c89aef76d175cec772957ad2af348836ae0b48b5e3",
        )

        self.assertEqual(
            hash_test,
            "f7a9219069cd013d8fe3a176fa12d978ce2fc453d28b0a8121faaf8439feb899",
        )

    def test_indices_desalineados(self) -> None:
        y_desordenado = self.y.iloc[::-1]

        with self.assertRaisesRegex(ValueError, "índices"):
            dividir_datos(self.X, y_desordenado)

    def test_indices_duplicados(self) -> None:
        X_duplicado = pd.concat([self.X, self.X.iloc[[0]]])
        y_duplicado = pd.concat([self.y, self.y.iloc[[0]]])

        with self.assertRaisesRegex(ValueError, "únicos"):
            dividir_datos(X_duplicado, y_duplicado)