#!/bin/sh
# Acceso al formulario de EMSE desde una instalación en ejecución.
set -eu
cd "$(dirname "$0")/.."
publicacion=$(docker compose --profile all port fastapi 8800 | head -n 1)
puerto=${publicacion##*:}
url="http://localhost:$puerto"
echo "Formulario: $url/formulario"
echo "Swagger: $url/docs"
if [ "$(uname -s)" = Darwin ] && [ -z "${SSH_CONNECTION:-}" ] && command -v pbcopy >/dev/null && command -v open >/dev/null; then
    clave=$(sed -n 's/^EMSE_API_KEY=//p' .env | head -n 1)
    if [ -n "$clave" ] && printf '%s' "$clave" | pbcopy; then
        echo "Formulario web listo para utilizar sin ingresar credenciales."
        echo "Swagger: pulsa Authorize y pega la API Key con Cmd + V."
        echo "La clave también está disponible en EMSE_API_KEY del archivo .env."
    else
        echo "Consulta EMSE_API_KEY en tu .env para autorizar la predicción."
    fi
    open "$url/formulario" || echo "Abre el enlace del formulario en tu navegador."
else
    echo "Usa la dirección del equipo que ejecuta Docker y la clave EMSE_API_KEY de su .env."
fi
