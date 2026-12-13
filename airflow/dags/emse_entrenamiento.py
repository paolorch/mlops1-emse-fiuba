"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.3.0

Pipeline de entrenamiento y evaluación de EMSE 2018.
"""

from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task


@dag(
    dag_id="emse_entrenamiento",
    description="Entrena, calibra y evalúa el clasificador de EMSE 2018.",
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

    @task(execution_timeout=timedelta(minutes=5), multiple_outputs=False)
    def preparar_particiones(fuente: dict) -> dict:
        """Ejecuta la depuración en el entorno ML y guarda las particiones por corrida."""
        import hashlib
        import json
        import os
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import boto3
        from airflow.sdk import get_current_context

        corrida = get_current_context()["run_id"]
        prefijo = f"emse/2018/ejecuciones/{corrida}"
        bucket = fuente["bucket"]
        s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
        with TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            csv = carpeta / "EMSE_DatosAbiertos.csv"
            s3.download_file(bucket, fuente["clave"], str(csv))
            with csv.open("rb") as entrada:
                if hashlib.file_digest(entrada, "sha256").hexdigest() != fuente["sha256"]:
                    raise ValueError("EMSE cambió entre la validación y el procesamiento.")

            entorno = os.environ.copy()
            entorno.pop("PYTHONPATH", None)
            entorno.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
            subprocess.run(
                [entorno["EMSE_PYTHON"], "-B", "-m", "emse_ml.particiones", tmp],
                cwd=Path(__file__).resolve().parent, env=entorno, check=True,
            )
            resumen = json.loads((carpeta / "particiones.json").read_text(encoding="utf-8"))
            for nombre in ("train", "test"):
                archivo = carpeta / f"{nombre}.csv.gz"
                clave = f"{prefijo}/{archivo.name}"
                s3.upload_file(str(archivo), bucket, clave)
                if s3.head_object(Bucket=bucket, Key=clave)["ContentLength"] != archivo.stat().st_size:
                    raise ValueError(f"Tamaño incorrecto en MinIO para {nombre}.")
                resumen[nombre]["clave"] = clave

            s3.put_object(Bucket=bucket, Key=f"{prefijo}/particiones.json",
                          Body=json.dumps(resumen, indent=2).encode(), ContentType="application/json")
        return {"bucket": bucket, "prefijo": prefijo, **resumen}

    @task(execution_timeout=timedelta(minutes=30), multiple_outputs=False)
    def buscar_modelos(particiones: dict) -> dict:
        """Evalúa los candidatos con TRAIN y publica los resultados por ejecución."""
        import json
        import os
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import boto3

        bucket = particiones["bucket"]
        prefijo = particiones["prefijo"]
        clave = particiones["train"]["clave"]
        if clave != f"{prefijo}/train.csv.gz":
            raise ValueError("La clave no corresponde a TRAIN de esta ejecución.")
        s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])

        with TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            s3.download_file(bucket, clave, str(carpeta / "train.csv.gz"))
            entorno = os.environ.copy()
            entorno.pop("PYTHONPATH", None)
            entorno.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
            subprocess.run(
                [entorno["EMSE_PYTHON"], "-B", "-m", "emse_ml.validacion_cruzada", tmp],
                cwd=Path(__file__).resolve().parent, env=entorno, check=True,
            )

            control = json.loads((carpeta / "busqueda.json").read_text(encoding="utf-8"))
            # El resumen de control se publica al final de la transferencia.
            for nombre in ("metricas_pliegues.csv", "resumen.csv", "puntajes_oof.csv", "busqueda.json"):
                archivo = carpeta / nombre
                destino = f"{prefijo}/busqueda/{nombre}"
                s3.upload_file(str(archivo), bucket, destino)
                remoto = s3.head_object(Bucket=bucket, Key=destino)
                if remoto["ContentLength"] != archivo.stat().st_size:
                    raise ValueError(f"Transferencia incompleta de {nombre}.")

        return {"bucket": bucket, "prefijo": prefijo, **control}

    @task(execution_timeout=timedelta(minutes=15), multiple_outputs=False)
    def ejecutar_etapa(datos: dict, etapa: str) -> dict:
        """Entrena y calibra el modelo, o lo evalúa en TEST, según la etapa indicada."""
        import json
        import os
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import boto3

        bucket, prefijo = datos["bucket"], datos["prefijo"]
        if etapa == "entrenar":
            entradas = ["train.csv.gz", "busqueda/puntajes_oof.csv",
                        "busqueda/metricas_pliegues.csv", "busqueda/resumen.csv"]
            salidas = ["umbrales.csv", "modelo_emse.joblib", "ajuste.json"]
        else:
            entradas = ["test.csv.gz", "modelo/modelo_emse.joblib", "modelo/ajuste.json"]
            salidas = ["evaluacion.json"]

        s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
        with TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            for nombre in entradas:
                s3.download_file(bucket, f"{prefijo}/{nombre}", str(carpeta / Path(nombre).name))

            entorno = os.environ.copy()
            entorno.pop("PYTHONPATH", None)
            entorno.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
            subprocess.run(
                [entorno["EMSE_PYTHON"], "-B", "-m", "emse_ml.ajuste_final", etapa, tmp],
                cwd=Path(__file__).resolve().parent, env=entorno, check=True,
            )
            for nombre in salidas:
                archivo = carpeta / nombre
                clave = f"{prefijo}/modelo/{nombre}"
                s3.upload_file(str(archivo), bucket, clave)
                if s3.head_object(Bucket=bucket, Key=clave)["ContentLength"] != archivo.stat().st_size:
                    raise ValueError(f"Transferencia incompleta de {nombre}.")
        return {"bucket": bucket, "prefijo": prefijo}

    @task(
        retries=1,
        retry_delay=timedelta(seconds=30),
        execution_timeout=timedelta(minutes=10),
        multiple_outputs=False,
    )
    def registrar_modelo(resultado: dict) -> dict:
        """Registra la búsqueda y el modelo calibrado en MLflow."""
        from airflow.sdk import get_current_context

        from emse_ml.registro import publicar

        corrida = get_current_context()["run_id"]
        return publicar(corrida, resultado["bucket"])

    particiones = preparar_particiones(validar_fuente())
    busqueda = buscar_modelos(particiones)

    ajuste = ejecutar_etapa.override(
        task_id="entrenar_y_calibrar"
    )(busqueda, "entrenar")

    evaluacion = ejecutar_etapa.override(
        task_id="evaluar_modelo"
    )(ajuste, "evaluar")

    registrar_modelo(evaluacion)


dag_emse = emse_entrenamiento()
