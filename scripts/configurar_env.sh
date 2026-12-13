#!/bin/sh
# FIUBA - MLOps I - EMSE Argentina 2018
# Alumno: André Paolo Rojas Chacón
# Docente: Facundo Adrián Lucianna
# Versión: 0.2.0

set -eu

cd "$(dirname "$0")/.."

if [ -f .env ]; then
    echo "Configuración existente. Se conserva el archivo .env."
    exit 0
fi

umask 077

temporal=$(mktemp .env.tmp.XXXXXX)
trap 'rm -f "$temporal"' EXIT

docker run --rm -i python:3.12-slim python - > "$temporal" <<'PYTHON'
import base64
import secrets

print("PG_PASSWORD=" + secrets.token_hex(16))
print("MINIO_SECRET_ACCESS_KEY=" + secrets.token_hex(16))
print("AIRFLOW_SECRET_KEY=" + secrets.token_hex(32))
print("AIRFLOW_API_JWT_SECRET=" + secrets.token_hex(32))
print("_AIRFLOW_WWW_USER_PASSWORD=" + secrets.token_hex(12))

fernet = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
print("AIRFLOW_FERNET_KEY=" + fernet)
PYTHON

echo "AIRFLOW_UID=$(id -u)" >> "$temporal"

mv "$temporal" .env
echo "Configuración generada correctamente."
