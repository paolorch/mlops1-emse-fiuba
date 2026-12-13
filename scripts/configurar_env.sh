#!/bin/sh
# FIUBA - MLOps I - EMSE Argentina 2018
# Alumno: André Paolo Rojas Chacón
# Docente: Facundo Adrián Lucianna
# Versión: 0.4.0

set -eu
cd "$(dirname "$0")/.."
umask 077

if [ -f .env ]; then
    if ! grep -q '^EMSE_API_KEY=' .env; then
        clave=$(docker run --rm python:3.12-slim python -c 'import secrets; print(secrets.token_hex(32))')
        [ "${#clave}" -eq 64 ] || exit 1
        printf '\nEMSE_API_KEY=%s\n' "$clave" >> .env
    fi
    grep -q '^EMSE_API_KEY=.' .env || { echo "EMSE_API_KEY está vacía." >&2; exit 1; }
    echo "Configuración existente conservada. Clave de API disponible."
    exit 0
fi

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
print("EMSE_API_KEY=" + secrets.token_hex(32))

fernet = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
print("AIRFLOW_FERNET_KEY=" + fernet)
PYTHON

echo "AIRFLOW_UID=$(id -u)" >> "$temporal"
mv "$temporal" .env
echo "Configuración generada correctamente."
