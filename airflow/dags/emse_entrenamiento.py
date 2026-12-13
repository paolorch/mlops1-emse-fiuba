"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.2.0

Validación de la fuente de datos del entrenamiento en MinIO.
"""

from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task


@dag(
    dag_id="emse_entrenamiento",
    description="Valida la encuesta EMSE 2018 almacenada en MinIO.",
    schedule=None,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "André Paolo Rojas Chacón"},
    tags=["FIUBA", "EMSE", "MLOps"],
)
def emse_entrenamiento():
    @task(retries=1, retry_delay=timedelta(seconds=15),
          execution_timeout=timedelta(minutes=3))
    def validar_fuente() -> dict:
        """Comprueba el CSV por bloques y entrega solo metadatos a Airflow."""
        import hashlib
        import os

        import boto3

        bucket = "data"
        clave = "emse/2018/raw/EMSE_DatosAbiertos.csv"
        esperado = "04f146ebf70d9a28fdf36443e1772b51004e55df1881ba2bdeec2ef1bcc7c9b5"
        cliente = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
        respuesta = cliente.get_object(Bucket=bucket, Key=clave)
        huella = hashlib.sha256()
        total = 0
        with respuesta["Body"] as flujo:
            while bloque := flujo.read(1024 * 1024):
                total += len(bloque)
                huella.update(bloque)

        if total != respuesta["ContentLength"] or huella.hexdigest() != esperado:
            raise ValueError("La fuente en MinIO no coincide con EMSE 2018.")

        return {"bucket": bucket, "clave": clave, "bytes": total, "sha256": esperado}

    validar_fuente()


dag_emse = emse_entrenamiento()
