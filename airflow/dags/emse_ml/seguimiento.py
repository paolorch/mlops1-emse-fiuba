"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.3.0

Registro de configuraciones y métricas de validación cruzada en MLflow.
"""

import argparse
import csv
import json
import math
import os
import re
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

EXPERIMENTO = "EMSE-2018"
ARCHIVOS = ("resumen.csv", "metricas_pliegues.csv", "busqueda.json")
METRICAS = ("F1", "Precision", "Recall", "Accuracy", "Balanced_accuracy", "ROC_AUC",
            "F1_TRAIN", "Tiempo_ajuste_s", "Columnas", "Peso_positivo")


def leer_csv(ruta: Path) -> list[dict]:
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def verificar(raiz: Path):
    resumen = leer_csv(raiz / "resumen.csv")
    detalle = leer_csv(raiz / "metricas_pliegues.csv")
    control = json.loads((raiz / "busqueda.json").read_text(encoding="utf-8"))
    codigos = {f"C{i:02}" for i in range(1, 17)}
    if len(resumen) != 16 or {r["Configuracion"] for r in resumen} != codigos:
        raise ValueError("Se requieren las 16 configuraciones de EMSE.")
    if len(detalle) != 80 or control["ajustes"] != 80 or control["registros_oof"] != 44060:
        raise ValueError("Búsqueda incompleta.")
    grupos = {}
    for fila in resumen:
        codigo = fila["Configuracion"]
        grupo = [r for r in detalle if r["Configuracion"] == codigo]
        if sorted(int(r["Particion"]) for r in grupo) != [1, 2, 3, 4, 5]:
            raise ValueError(f"Pliegues inválidos en {codigo}.")
        promedio = mean(float(r["F1"]) for r in grupo)
        if not math.isclose(promedio, float(fila["F1_CV"]), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"F1 inconsistente en {codigo}.")
        grupos[codigo] = grupo
    mejor = max(resumen, key=lambda r: float(r["F1_CV"]))
    if mejor["Configuracion"] != control["mejor_a_050"] or not math.isclose(
        float(mejor["F1_CV"]), control["f1_cv_a_050"], abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("El control de la búsqueda no coincide con el resumen.")
    return resumen, grupos, control


def registrar(corrida: str, bucket: str = "data") -> str:
    import boto3
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    if not re.fullmatch(r"[a-zA-Z0-9_.:+-]+", corrida):
        raise ValueError("Identificador de ejecución inválido.")
    prefijo = f"emse/2018/ejecuciones/{corrida}/busqueda"
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"])
    cliente = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))

    with TemporaryDirectory() as tmp:
        raiz = Path(tmp)
        huella = sha256()
        for nombre in ARCHIVOS:
            ruta = raiz / nombre
            s3.download_file(bucket, f"{prefijo}/{nombre}", str(ruta))
            huella.update(ruta.read_bytes())
        resumen, grupos, control = verificar(raiz)
        exp = cliente.get_experiment_by_name(EXPERIMENTO)
        eid = exp.experiment_id if exp else cliente.create_experiment(EXPERIMENTO)
        filtro = f"tags.airflow_run_id = '{corrida}'"
        previos = {}
        for run in cliente.search_runs([eid], filter_string=filtro, max_results=100):
            clave = run.data.tags.get("configuracion")
            if clave in previos or run.data.tags.get("sha256_busqueda") != huella.hexdigest():
                raise ValueError("Ejecución duplicada o archivos modificados en MinIO.")
            previos[clave] = run

        def obtener(codigo: str, nombre: str, padre: str = ""):
            etiquetas = {"airflow_run_id": corrida, "configuracion": codigo,
                         "sha256_busqueda": huella.hexdigest(), "origen": f"s3://{bucket}/{prefijo}"}
            if padre:
                etiquetas["mlflow.parentRunId"] = padre
            anterior = previos.get(codigo)
            if anterior and anterior.data.tags.get("mlflow.parentRunId", "") != padre:
                raise ValueError("La jerarquía de registros no coincide.")
            return anterior or cliente.create_run(eid, tags=etiquetas, run_name=nombre)

        principal = obtener("busqueda", corrida)
        padre = principal.info.run_id
        instante = int(time.time() * 1000)
        for fila in resumen:
            codigo = fila["Configuracion"]
            run = obtener(codigo, f"{codigo} - {fila['Modelo']}", padre)
            rid = run.info.run_id
            if run.info.status != "FINISHED":
                parametros = json.loads(fila["Parametros"])
                params = [Param(k, str(v)) for k, v in parametros.items()]
                params.extend([Param("modelo", fila["Modelo"]), Param("umbral", "0.5")])
                valores = [Metric(k, float(v), instante, 0) for k, v in fila.items()
                           if k not in ("Modelo", "Parametros", "Configuracion")]
                for pliegue in grupos[codigo]:
                    for k in METRICAS:
                        if pliegue.get(k):
                            valores.append(Metric("pliegue_" + k, float(pliegue[k]),
                                                  instante, int(pliegue["Particion"])))
                # Permite reanudar una ejecución interrumpida sin repetir los pasos guardados.
                if codigo in previos:
                    pasos = {k: {m.step for m in cliente.get_metric_history(rid, k)}
                             for k in run.data.metrics}
                    valores = [m for m in valores if m.step not in pasos.get(m.key, set())]
                if valores or params:
                    cliente.log_batch(rid, metrics=valores, params=params)
                cliente.set_terminated(rid)

        if principal.info.status != "FINISHED":
            for nombre in ARCHIVOS:
                cliente.log_artifact(padre, str(raiz / nombre), artifact_path="busqueda")
            cliente.log_param(padre, "mejor_a_050", control["mejor_a_050"])
            for k in ("ajustes", "configuraciones", "registros_oof", "f1_cv_a_050"):
                cliente.log_metric(padre, k, float(control[k]))

        hijos = cliente.search_runs([eid], filter_string=f"tags.mlflow.parentRunId = '{padre}'")
        registros = {r.data.tags["configuracion"]: r for r in hijos}
        if len(hijos) != 16 or set(registros) != set(grupos):
            raise RuntimeError("MLflow no contiene las 16 configuraciones esperadas.")
        for fila in resumen:
            run = registros[fila["Configuracion"]]
            historial = cliente.get_metric_history(run.info.run_id, "pliegue_F1")
            if run.info.status != "FINISHED" or sorted(m.step for m in historial) != [1, 2, 3, 4, 5]:
                raise RuntimeError("Hay métricas de pliegue pendientes o duplicadas.")
            if not math.isclose(run.data.metrics["F1_CV"], float(fila["F1_CV"]), abs_tol=1e-12):
                raise RuntimeError("El F1 de MLflow no coincide con MinIO.")
        objetos = cliente.list_artifacts(padre, "busqueda")
        if not set(ARCHIVOS).issubset({Path(o.path).name for o in objetos}):
            raise RuntimeError("Faltan artefactos de búsqueda.")
        if principal.info.status != "FINISHED":
            cliente.set_terminated(padre)
        print(f"Experimento {EXPERIMENTO} | ID {eid} | Run principal {padre}")
        print("Verificados 16 registros hijos, 80 valores F1 por pliegue y 3 artefactos.")
        print(f"Mejor a 0,50: {control['mejor_a_050']} | F1 CV: {control['f1_cv_a_050']:.6f}")
        return padre


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrida")
    registrar(parser.parse_args().corrida)
