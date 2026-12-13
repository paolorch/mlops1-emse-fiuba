#!/bin/sh
# FIUBA - CEIA | MLOps I - EMSE Argentina 2018
# Alumno: André Paolo Rojas Chacón
# Docente: Facundo Adrián Lucianna
# Versión: 0.5.0
# Despliega los servicios, entrena el modelo y comprueba la inferencia.

set -eu
cd "$(dirname "$0")/.."
dag=emse_entrenamiento

compose() { docker compose --profile all "$@"; }
flujo() { compose exec -T airflow-scheduler airflow dags "$@"; }
fallar() { echo "ERROR: $*" >&2; exit 1; }

echo "[1/6] Configuración del proyecto"
docker info >/dev/null || fallar "Inicia Docker y vuelve a ejecutar la demo."
docker compose version
sh scripts/configurar_env.sh
compose config --quiet

echo "[2/6] Construcción de las imágenes"
# El worker incluye la imagen base de Airflow mediante additional_contexts.
compose build postgres airflow-worker mlflow fastapi

echo "[3/6] Preparación de MinIO y verificación de EMSE"
compose up -d --no-build --wait --wait-timeout 240 s3
verificar_buckets() {
    compose exec -T s3 sh -ec '
        export MC_HOST_emselocal="http://${MINIO_ROOT_USER}:${MINIO_ROOT_PASSWORD}@localhost:9000"
        mc ls emselocal/data >/dev/null
        mc ls emselocal/mlflow >/dev/null
    '
}
if ! verificar_buckets 2>/dev/null; then
    compose run --rm --no-deps -T create_s3_buckets
fi
verificar_buckets || fallar "Verifica los buckets data y mlflow en MinIO."
sh scripts/cargar_emse.sh

echo "[4/6] Inicio de Airflow, MLflow y FastAPI"
compose up -d --no-build --wait --wait-timeout 600 \
    postgres redis airflow-apiserver airflow-scheduler airflow-worker \
    airflow-dag-processor airflow-triggerer mlflow fastapi

# El registro del DAG puede tardar después del primer inicio del scheduler.
intento=0
until flujo list | grep -Eq '^[[:space:]]*emse_entrenamiento[[:space:]]*\|'; do
    intento=$((intento + 1))
    if [ "$intento" -ge 24 ]; then
        flujo list-import-errors
        fallar "Airflow todavía no reconoce el DAG $dag."
    fi
    sleep 5
done

echo "[5/6] Entrenamiento y registro del modelo"
corrida="manual__emse_$(date -u +%Y%m%dT%H%M%SZ)_$$"
echo "Ejecución: $corrida"
flujo unpause "$dag"
flujo trigger "$dag" --run-id "$corrida"

intento=0
while :; do
    sleep 15
    salida=$(flujo state "$dag" "$corrida")
    estado=$(printf '%s\n' "$salida" | tr -d '\r' | tail -n 1)
    echo "Airflow: $estado"
    case "$estado" in
        success) break ;;
        failed)
            compose exec -T airflow-scheduler airflow tasks states-for-dag-run "$dag" "$corrida"
            fallar "Revisa la tarea fallida en Airflow para $corrida."
            ;;
        queued|running) ;;
        *) fallar "Estado inesperado para $corrida. Revisa Airflow." ;;
    esac
    intento=$((intento + 1))
    [ "$intento" -lt 160 ] || fallar "Se agotó la espera. Comprueba $corrida antes de repetir."
done

echo "[6/6] Verificación del modelo y de POST /predict/"
compose exec -T airflow-worker python - "$corrida" <<'PY'
import sys
from mlflow import MlflowClient

cliente = MlflowClient(tracking_uri="http://mlflow:5000")
modelo = cliente.get_model_version_by_alias("EMSE-2018", "candidato")
if modelo.status != "READY" or modelo.tags.get("airflow_run_id") != sys.argv[1]:
    raise SystemExit("El candidato de MLflow no corresponde a la ejecución actual.")
print(f"MLflow: {modelo.name} v{modelo.version} | {modelo.tags.get('configuracion')}")
PY
compose exec -T fastapi python - < scripts/verificar_api.py

echo "Entrenamiento e inferencia verificados."
echo "Clave para Authorize: consulta EMSE_API_KEY en el archivo local .env."
for servicio in fastapi:8800 airflow-apiserver:8080 mlflow:5000 s3:9001; do
    nombre=${servicio%:*}
    direccion=$(compose port "$nombre" "${servicio#*:}")
    ruta=/
    [ "$nombre" != fastapi ] || ruta=/docs
    echo "$nombre: http://localhost:${direccion##*:}$ruta"
done

# Apertura de la interfaz web y copia de la clave en macOS.
sh scripts/abrir_formulario.sh
