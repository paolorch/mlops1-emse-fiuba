#!/bin/sh
# FIUBA - CEIA | MLOps I - EMSE Argentina 2018 | v0.2.0
# Alumno: André Paolo Rojas Chacón
# Docente: Facundo Adrián Lucianna
# Carga la encuesta original en MinIO y verifica su integridad.

set -eu
cd "$(dirname "$0")/.."
csv=datos/EMSE_DatosAbiertos.csv
objeto=data/emse/2018/raw/EMSE_DatosAbiertos.csv
esperado=04f146ebf70d9a28fdf36443e1772b51004e55df1881ba2bdeec2ef1bcc7c9b5

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum
    else
        shasum -a 256
    fi
}

minio() {
    docker compose --profile all exec -T s3 sh -ec '
        export MC_HOST_emselocal="http://${MINIO_ROOT_USER}:${MINIO_ROOT_PASSWORD}@localhost:9000"
        mc "$1" "emselocal/$2"
    ' sh "$1" "$objeto"
}

# Admitir también la distribución comprimida desde un clon limpio.
if [ ! -f "$csv" ] && [ -f "$csv.gz" ]; then
    temporal=$(mktemp)
    trap 'rm -f "$temporal"' EXIT
    gzip -dc "$csv.gz" > "$temporal"
    csv=$temporal
fi
[ -s "$csv" ] || { echo "Falta el CSV de EMSE o su copia .gz." >&2; exit 1; }
local_hash=$(sha256 < "$csv")
[ "${local_hash%% *}" = "$esperado" ] || {
    echo "SHA-256 local incorrecto. Carga cancelada." >&2
    exit 1
}

if ! minio stat >/dev/null 2>&1; then
    minio pipe < "$csv"
fi

# Verificar el contenido remoto también en ejecuciones posteriores.
remoto=$(minio cat | sha256)
[ "${remoto%% *}" = "$esperado" ] || {
    echo "No se pudo verificar el objeto remoto. Revisar MinIO." >&2
    exit 1
}
echo "EMSE verificada en s3://$objeto"
echo "SHA-256: $esperado"
