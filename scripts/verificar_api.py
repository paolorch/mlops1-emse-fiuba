"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.4.0

Pruebas HTTP con encuestas de TEST y el modelo registrado en MLflow.
"""

import json
import math
from io import BytesIO
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def solicitar(ruta, cuerpo=None, clave=None, esperado=200):
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    solicitud = Request("http://127.0.0.1:8800" + ruta, data=datos,
                        headers={"Content-Type": "application/json"})
    if clave:
        solicitud.add_header("api-key", clave)
    try:
        with urlopen(solicitud, timeout=120) as respuesta:
            estado, contenido = respuesta.status, json.load(respuesta)
    except HTTPError as error:
        estado, contenido = error.code, None
    if estado != esperado:
        raise RuntimeError(f"{ruta}: HTTP {estado}, esperado {esperado}")
    return contenido


def verificar(datos, modelo, version):
    import pandas as pd

    clave = os.environ["EMSE_API_KEY"]
    ruta = "/predict/"
    if datos.shape != (11016, 69) or not datos.index.is_unique:
        raise ValueError("Partición de prueba inesperada.")
    if {"q24", "q25", "q26", "Objetivo"}.intersection(datos):
        raise ValueError("TEST incluye variables excluidas.")

    completa = datos.dropna().head(1)
    incompleta = datos[datos[["q4", "q5"]].isna().any(axis=1)].head(1)
    muestra = pd.concat([completa, incompleta])
    if len(muestra) != 2:
        raise ValueError("Se requieren una encuesta completa y otra con faltantes.")

    referencia = modelo.predict(muestra)
    for indice, fila in muestra.iterrows():
        # JSON representa los faltantes como null y los códigos como enteros.
        valores = {
            k: None if pd.isna(v) else float(v) if k in ("q4", "q5") else int(v)
            for k, v in fila.items()
        }
        cuerpo = {"features": valores}
        salida = solicitar(ruta, cuerpo, clave)
        esperada = referencia.loc[indice]
        clase = "Sí" if esperada["clase"] == 1 else "No"
        if salida["version_modelo"] != int(version) or salida["clase"] != clase:
            raise ValueError("La versión o la clase difieren de MLflow.")
        if not math.isclose(salida["probabilidad"], esperada["probabilidad"],
                            rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError("La probabilidad difiere de MLflow.")
    print(f"POST {ruta} | 2 encuestas reales | HTTP 200 | Coincidencia con MLflow v{version}")

    solicitar(ruta, cuerpo, esperado=403)
    solicitar(ruta, cuerpo, "invalida", 403)
    for cambio in ({"q22": 9}, {"q1": 8}, {"q24": 1}):
        solicitar(ruta, {"features": {**valores, **cambio}}, clave, 422)
    print("Sin clave y clave incorrecta: 403 | Entradas inválidas: 422")


def main():
    import boto3
    import mlflow
    import mlflow.pyfunc
    import pandas as pd

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    version = mlflow.MlflowClient().get_model_version_by_alias("EMSE-2018", "candidato")
    corrida = version.tags["airflow_run_id"]
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
    objeto = s3.get_object(Bucket="data", Key=f"emse/2018/ejecuciones/{corrida}/test.csv.gz")
    with objeto["Body"] as flujo:
        datos = pd.read_csv(BytesIO(flujo.read()), compression="gzip",
                            index_col="Indice", float_precision="round_trip")
    datos.pop("Objetivo")
    modelo = mlflow.pyfunc.load_model(f"models:/EMSE-2018/{version.version}")
    verificar(datos, modelo, version.version)


if __name__ == "__main__":
    main()
