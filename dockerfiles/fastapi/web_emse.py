"""FIUBA · CEIA · Operaciones de Aprendizaje Automático I.
Alumno: André Paolo Rojas Chacón. Docente: Facundo Adrián Lucianna.
Formulario de consulta y demostración con dos encuestas fijas de TEST.
"""

import json
import os
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from esquemas import EJEMPLO, Entrada, Resultado


# Índices originales de las encuestas A y B en la partición TEST.
ENCUESTAS = {
    "A": EJEMPLO["features"],
    "B": {
        "q1": 5,
        "q2": 1,
        "q3": 5,
        "q4": 1.64,
        "q5": 54.0,
        "q6": 2,
        "q10": 1,
        "q15": 8,
        "q16": 1,
        "q17": 1,
        "q18": 1,
        "q19": 1,
        "q22": 5,
        "q23": 3,
        "q27": 4,
        "q28": 6,
        "q29": 1,
        "q30": 1,
        "q31": 1,
        "q32": 2,
        "q33": 1,
        "q34": 3,
        "q35": 2,
        "q36": 7,
        "q37": 3,
        "q38": 2,
        "q39": 2,
        "q40": 1,
        "q41": 1,
        "q42": 1,
        "q43": 1,
        "q44": 1,
        "q45": 4,
        "q46": 2,
        "q47": 2,
        "q48": 2,
        "q49": 8,
        "q50": 8,
        "q51": 3,
        "q52": 1,
        "q53": 1,
        "q54": 1,
        "q55": 3,
        "q56": 4,
        "q57": 3,
        "q58": 1,
        "q59": 7,
        "q60": 7,
        "q61": 4,
        "q62": 4,
        "q63": 1,
        "q64": 1,
        "q65": 1,
        "q66": 1,
        "q67": 2,
        "q68": 1,
        "q69": 2,
        "q70": 6,
        "q71": 3,
        "q72": 2,
        "q73": 7,
        "q74": 2,
        "q75": 2,
        "q76": 3,
        "q77": 2,
        "q78": 1,
        "q79": 1,
        "q80": 3,
        "q81": 4
    },
}


def instalar_formulario(app, autenticar, predecir):
    """Agrega las vistas de EMSE sin modificar el esquema público de la API."""

    @app.get("/formulario", include_in_schema=False)
    def formulario():
        plantilla = Path(__file__).with_name("formulario.html").read_text(encoding="utf-8")
        ejemplos = json.dumps(list(ENCUESTAS.values()), allow_nan=False)
        return HTMLResponse(plantilla.replace("__ENCUESTAS__", ejemplos),
                            headers={"Cache-Control": "no-store"})

    @app.post("/formulario/test/{caso}", include_in_schema=False, response_model=Resultado)
    async def probar_encuesta(caso: Literal["A", "B"], request: Request):
        """Solo admite el identificador de un caso conocido por el servidor."""
        if request.query_params or await request.body():
            raise HTTPException(422, "La demostración solo admite el caso A o B.")
        entrada = Entrada(features=ENCUESTAS[caso])
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(clasificar, entrada)

    @app.post("/formulario/clasificar", include_in_schema=False, response_model=Resultado)
    def clasificar(entrada: Entrada):
        """Procesa las respuestas del formulario con la clave del servidor."""
        clave = os.getenv("EMSE_API_KEY")
        if not clave:
            raise HTTPException(503, "Falta configurar el servicio.")
        autenticar(clave)
        return predecir(entrada)
