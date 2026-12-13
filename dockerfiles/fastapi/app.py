"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.4.0

Servicio de inferencia del clasificador registrado en MLflow.
"""

import logging
import os
import secrets
from threading import Lock

import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader

from esquemas import EJEMPLO, Entrada, Resultado
from web_emse import instalar_formulario

NOMBRE = "EMSE-2018"
ALIAS = "candidato"
app = FastAPI(
    title="EMSE Argentina 2018",
    version="0.4.0",
    description=(
        "Clasificación retrospectiva de la respuesta a q24 sobre ideación suicida declarada "
        "en los últimos 12 meses. Uso académico, sin finalidad clínica. "
        "Pruebe el ejemplo de un estudiante real de TEST con Authorize y Try it out. "
        "Envíe las 69 preguntas con sus códigos, q4 en metros y q5 en kilogramos. "
        "Use null para respuestas omitidas. Para q1 se admiten códigos 3 a 7."
    ),
)
cabecera = APIKeyHeader(name="api-key", auto_error=False)
bloqueo = Lock()
cache = None
log = logging.getLogger("uvicorn.error")


def autenticar(clave: str | None = Security(cabecera)) -> None:
    esperada = os.getenv("EMSE_API_KEY")
    if not esperada or not clave or not secrets.compare_digest(clave.encode(), esperada.encode()):
        raise HTTPException(403, "Clave de API inválida.")


def obtener_modelo():
    """Consulta el alias y carga una nueva versión solo cuando cambia."""
    global cache
    import mlflow
    import mlflow.pyfunc
    from mlflow import MlflowClient

    with bloqueo:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        version = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
        if version.status != "READY":
            raise RuntimeError("Modelo pendiente.")
        numero = int(version.version)
        if cache is None or cache[0] != numero:
            modelo = mlflow.pyfunc.load_model(f"models:/{NOMBRE}/{numero}")
            umbral = float(MlflowClient().get_run(version.run_id).data.metrics["final_Umbral_calibrado"])
            cache = numero, modelo, umbral
        return cache


@app.get("/", summary="Consultar el servicio")
def informacion():
    """Informa el modelo registrado, su alias y la versión cargada en memoria."""
    return {"version": app.version, "modelo": NOMBRE, "alias": ALIAS, "version_en_memoria": cache[0] if cache else None,
            "documentacion": "/docs"}


@app.post(
    "/predict/", response_model=Resultado, dependencies=[Depends(autenticar)],
    summary="Clasificar una encuesta EMSE",
    responses={403: {"description": "Clave ausente o incorrecta"},
               503: {"description": "Modelo no disponible"}},
)
def predecir(entrada: Entrada = Body(openapi_examples={
    "real": {"summary": "Estudiante real de TEST", "value": EJEMPLO}
})):
    """Clasifica la respuesta declarada a q24 a partir de las 69 preguntas de la EMSE. Requiere la clave en el encabezado api-key."""
    try:
        version, modelo, umbral = obtener_modelo()
    except Exception as error:
        log.error("No se pudo recuperar el modelo: %s", type(error).__name__)
        raise HTTPException(503, "No se pudo recuperar el modelo registrado.") from None

    datos = pd.DataFrame([entrada.features.model_dump()], dtype=float)
    fila = modelo.predict(datos).iloc[0]
    probabilidad = float(fila["probabilidad"])
    if int(fila["clase"]) != int(probabilidad >= umbral):
        raise HTTPException(503, "El umbral registrado no coincide con el modelo.")
    return Resultado(
        clase="Sí" if fila["clase"] == 1 else "No",
        probabilidad=probabilidad,
        umbral_probabilidad=umbral,
        version_modelo=version,
    )

# Interfaz web para demostración y consulta del modelo EMSE.
instalar_formulario(app, autenticar, predecir)
