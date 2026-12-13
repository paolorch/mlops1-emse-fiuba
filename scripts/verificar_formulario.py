"""Prueba la demo y la API privada en el contenedor FastAPI de EMSE."""
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from web_emse import ENCUESTAS

clave = os.environ["EMSE_API_KEY"]


def consultar(ruta, esperado=200, metodo="GET", cuerpo=None, token=None):
    cabeceras = {}
    if token:
        cabeceras["api-key"] = token
    datos = None
    if cuerpo is not None:
        datos = json.dumps(cuerpo).encode()
        cabeceras["Content-Type"] = "application/json"
    peticion = Request("http://127.0.0.1:8800" + ruta, data=datos,
                       headers=cabeceras, method=metodo)
    try:
        with urlopen(peticion, timeout=120) as respuesta:
            codigo = respuesta.status
            texto = respuesta.read().decode()
    except HTTPError as error:
        codigo, texto = error.code, ""
    if codigo != esperado:
        raise RuntimeError(f"{ruta} devolvió {codigo}, se esperaba {esperado}")
    print(metodo, ruta, codigo)
    return texto


html = consultar("/formulario")
assert "api-key" not in html and "EMSE_API_KEY" not in html
assert clave and clave not in html and "__ENCUESTAS__" not in html
assert "data:image/webp;base64," in html
consultar("/docs")
assert set(json.loads(consultar("/openapi.json"))["paths"]) == {"/", "/predict/"}
for caso, valores in ENCUESTAS.items():
    ruta = "/formulario/test/" + caso
    cuerpo = {"features": valores}
    demo = json.loads(consultar(ruta, metodo="POST"))
    api = json.loads(consultar("/predict/", 200, "POST", cuerpo, clave))
    assert demo == api, "La demo y la API difieren"
    manual = json.loads(consultar("/formulario/clasificar", 200, "POST", cuerpo))
    assert manual == api, "La consulta manual y la API difieren"
    print(caso, demo)
    consultar(ruta, 422, "POST", cuerpo)
    consultar("/predict/", 403, "POST", cuerpo)
    consultar("/predict/", 403, "POST", cuerpo, "incorrecta")
consultar("/formulario/clasificar", 422, "POST", {})
consultar("/formulario/test/C", 422, "POST")
consultar("/formulario/test/A?q1=4", 422, "POST")
consultar("/predict/", 422, "POST", {}, clave)
print("Formulario y predicciones verificados.")
