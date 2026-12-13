"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.3.0

Publicación del modelo calibrado de EMSE y sus métricas en MLflow.
"""

import argparse
import json
import os
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

NOMBRE = "EMSE-2018"
ALIAS = "candidato"


class PredictorEMSE:
    """Adaptador pyfunc que delega la predicción en el modelo EMSE."""

    def __init__(self, modelo):
        self.modelo = modelo

    def predict(self, datos):
        return self.modelo.predecir(datos)


def _load_pyfunc(path):
    """Carga el clasificador y las transformaciones en el entorno de inferencia."""
    import joblib

    ruta = Path(path)
    if ruta.is_dir():
        ruta = ruta / "modelo_emse.joblib"
    return PredictorEMSE(joblib.load(ruta))


def empaquetar(raiz: Path) -> Path:
    """Empaqueta el modelo y el código de emse_ml en formato pyfunc de MLflow."""
    import mlflow.pyfunc

    paquete = raiz / "emse_ml"
    paquete.mkdir()
    for nombre in ("__init__", "depuracion", "preparacion", "modelos", "seleccion", "registro"):
        shutil.copyfile(Path(__file__).with_name(nombre + ".py"), paquete / (nombre + ".py"))

    destino = raiz / "modelo"
    mlflow.pyfunc.save_model(
        path=str(destino),
        loader_module="emse_ml.registro",
        data_path=str(raiz / "modelo_emse.joblib"),
        code_paths=[str(paquete)],
        pip_requirements=[
            "mlflow==3.16.1", "numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0",
            "scikit-learn==1.8.0", "joblib==1.5.3", "threadpoolctl==3.6.0", "xgboost==3.4.1",
        ],
    )
    return destino


def publicar(corrida: str, bucket: str = "data") -> dict:
    """Registra el modelo evaluado y actualiza el alias candidato si es la versión más reciente."""
    import boto3
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from .seguimiento import registrar

    padre = registrar(corrida, bucket)
    cliente = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
    origen = f"emse/2018/ejecuciones/{corrida}/modelo"
    with TemporaryDirectory() as temporal:
        raiz = Path(temporal)
        for nombre in ("modelo_emse.joblib", "evaluacion.json", "ajuste.json", "umbrales.csv"):
            s3.download_file(bucket, f"{origen}/{nombre}", str(raiz / nombre))
        resultado = json.loads((raiz / "evaluacion.json").read_text(encoding="utf-8"))
        huella = sha256((raiz / "modelo_emse.joblib").read_bytes()).hexdigest()
        if huella != resultado["sha256_modelo"]:
            raise ValueError("La huella del modelo no coincide con la evaluación.")

        try:
            cliente.get_registered_model(NOMBRE)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            cliente.create_registered_model(NOMBRE)

        versiones = [v for v in cliente.search_model_versions(f"name = '{NOMBRE}'")
                     if v.run_id == padre]
        if len(versiones) > 1:
            raise ValueError("Hay varias versiones para la misma ejecución.")
        if versiones:
            version = versiones[0]
            if version.tags.get("sha256") != huella:
                raise ValueError("El modelo cambió después del registro.")
        else:
            paquete = empaquetar(raiz)
            cliente.log_artifacts(padre, str(paquete), artifact_path="modelo")
            for nombre in ("evaluacion.json", "ajuste.json", "umbrales.csv"):
                cliente.log_artifact(padre, str(raiz / nombre), artifact_path="evaluacion")
            cliente.set_tag(padre, "seleccion", resultado["Configuracion"])
            for k in ("Umbral", "Umbral_calibrado", "F1_CV", "F1_OOF", "F1_TRAIN"):
                cliente.log_metric(padre, "final_" + k, float(resultado[k]))
            for k, v in resultado["TEST"].items():
                if isinstance(v, (int, float)):
                    cliente.log_metric(padre, "test_" + k, float(v))

            uri = cliente.get_run(padre).info.artifact_uri.rstrip("/") + "/modelo"
            version = cliente.create_model_version(
                NOMBRE, source=uri, run_id=padre,
                tags={"sha256": huella, "airflow_run_id": corrida,
                      "configuracion": resultado["Configuracion"]},
            )

        if version.status != "READY":
            raise RuntimeError(f"Estado de la versión: {version.status}")
        descarga = raiz / "descarga"
        descarga.mkdir()
        directorio = cliente.download_artifacts(padre, "modelo", str(descarga))
        copia, = Path(directorio).rglob("modelo_emse.joblib")
        if sha256(Path(copia).read_bytes()).hexdigest() != huella:
            raise ValueError("El artefacto recuperado no coincide con el original.")

        # Reprocesar una corrida antigua no debe desplazar a un candidato más reciente.
        if int(version.version) == max([int(version.version)] + [
            int(v.version) for v in cliente.search_model_versions(f"name = '{NOMBRE}'")
        ]):
            cliente.set_registered_model_alias(NOMBRE, ALIAS, version.version)
            if cliente.get_model_version_by_alias(NOMBRE, ALIAS).version != version.version:
                raise RuntimeError("No se pudo verificar el alias.")

        return {"modelo": NOMBRE, "version": str(version.version), "estado": version.status,
                "run_id": padre, "configuracion": resultado["Configuracion"],
                "f1_test": resultado["TEST"]["F1"], "sha256": huella}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrida")
    print(json.dumps(publicar(parser.parse_args().corrida), indent=2))
