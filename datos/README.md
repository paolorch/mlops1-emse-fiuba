# EMSE Argentina 2018

## Fuente

Ministerio de Salud de la Nación Argentina.
Tercera Encuesta Mundial de Salud Escolar, 2018.

[Dataset oficial y documentación](https://datos.gob.ar/dataset/salud-base-datos-3deg-encuesta-mundial-salud-escolar-emse-con-resultados-nacionales-argentina)

## Licencia

[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

## Archivo

- Nombre original: EMSE_DatosAbiertos.csv
- Registros originales: 56 981
- Preguntas del cuestionario: 72
- Tamaño original: 108 114 221 bytes
- Formato de distribución: gzip

El archivo se distribuye comprimido, sin modificar el contenido
original de la encuesta.

## Integridad

SHA-256 del CSV descomprimido:

`04f146ebf70d9a28fdf36443e1772b51004e55df1881ba2bdeec2ef1bcc7c9b5`

## Almacenamiento

El script scripts/cargar_emse.sh verifica la integridad del
archivo y gestiona su incorporación a MinIO.

Ruta de almacenamiento:

`s3://data/emse/2018/raw/EMSE_DatosAbiertos.csv`
