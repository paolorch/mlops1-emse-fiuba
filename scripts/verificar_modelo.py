"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.3.0

Prueba de integración del modelo registrado en el entorno de inferencia.
"""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


def verificar(modelo, carpeta: Path, referencia: dict) -> None:
    datos = pd.read_csv(carpeta / "test.csv.gz", index_col="Indice", float_precision="round_trip")
    y = datos.pop("Objetivo")
    if datos.shape != (11016, 69) or not datos.index.is_unique or y.sum() != 2370:
        raise ValueError("La partición de prueba no corresponde a EMSE 2018.")
    if {"q24", "q25", "q26"}.intersection(datos.columns):
        raise ValueError("Se encontraron variables excluidas en TEST.")

    salida = modelo.predict(datos)
    if not salida.index.equals(datos.index) or not np.isfinite(salida.to_numpy()).all():
        raise ValueError("Predicciones incompletas o desalineadas.")
    p = salida["probabilidad"]
    clase = salida["clase"]
    if not p.between(0, 1).all():
        raise ValueError("Probabilidades fuera de rango.")
    np.testing.assert_array_equal(clase, p >= referencia["Umbral_calibrado"])
    np.testing.assert_array_equal(clase, salida["puntaje"] >= referencia["Umbral"])

    matriz = confusion_matrix(y, clase, labels=[0, 1]).tolist()
    f1 = f1_score(y, clase)
    auc = roc_auc_score(y, p)
    esperado = referencia["TEST"]
    np.testing.assert_array_equal(matriz, esperado["Matriz"])
    np.testing.assert_allclose([f1, auc], [esperado["F1"], esperado["ROC_AUC"]], rtol=0, atol=1e-8)

    # La API procesará también encuestas individuales.
    individual = modelo.predict(datos.iloc[[0]])
    pd.testing.assert_frame_equal(individual, salida.iloc[[0]], check_exact=False, rtol=1e-6, atol=1e-8)
    print(f"TEST: {len(y)} filas | F1: {f1:.9f} | ROC-AUC: {auc:.9f}")
    print("Matriz:", matriz)
    print("Inferencia individual y por lote verificadas.")


def main() -> None:
    import boto3
    import mlflow
    import mlflow.pyfunc
    import mlflow.artifacts
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    cliente = MlflowClient()
    version = cliente.get_model_version_by_alias("EMSE-2018", "candidato")
    if version.status != "READY":
        raise RuntimeError(f"Estado del modelo: {version.status}")
    corrida = version.tags["airflow_run_id"]
    print(f"MLflow {mlflow.__version__} | Versión {version.version} | {corrida}", flush=True)

    with TemporaryDirectory() as temporal:
        carpeta = Path(temporal)
        s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
        for clave in ("test.csv.gz", "modelo/evaluacion.json"):
            destino = carpeta / Path(clave).name
            s3.download_file("data", f"emse/2018/ejecuciones/{corrida}/{clave}", str(destino))
        ref = json.loads((carpeta / "evaluacion.json").read_text(encoding="utf-8"))

        # Resolver una vez el alias y descargar esa versión concreta.
        uri = f"models:/EMSE-2018/{version.version}"
        ruta = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=temporal))
        archivo, = ruta.rglob("modelo_emse.joblib")
        huella = hashlib.sha256(archivo.read_bytes()).hexdigest()
        if not huella == version.tags["sha256"] == ref["sha256_modelo"]:
            raise ValueError("El modelo descargado difiere del evaluado.")
        print("SHA-256 verificado:", huella, flush=True)
        verificar(mlflow.pyfunc.load_model(str(ruta)), carpeta, ref)


if __name__ == "__main__":
    main()
