[Inicio](../README.md) · [Documentación técnica](DOCUMENTACION_TECNICA.md)

# **Manual de instalación y uso**

**EMSE Argentina 2018 · Operaciones de Aprendizaje Automático I**  
Facultad de Ingeniería de la Universidad de Buenos Aires · CEIA  
**Alumno** André Paolo Rojas Chacón · **Docente** Facundo Adrián Lucianna

**Objetivo de la primera ejecución** · Entrenar el modelo, comprobar el registro en MLflow y consultar dos encuestas reales desde el navegador.

| Punto de partida | Siguiente paso |
|:---|:---|
| Primera instalación | [Verificar Docker](#1-requisitos) y [obtener el proyecto](#2-descarga-del-proyecto) |
| Proyecto descargado | [Abrir la carpeta](#3-preparación-del-entorno) y [ejecutar el despliegue](#4-despliegue-automático) |
| Servicios activos | [Consultar el formulario](#6-formulario-web) o [probar Swagger](#7-consultas-mediante-swagger) |
| Revisar el entrenamiento | [Accesos y credenciales](#5-acceso-a-los-servicios) · [Airflow](#8-orquestación-con-apache-airflow) · [MLflow](#9-experimentos-y-modelos-en-mlflow) · [MinIO](#10-almacenamiento-en-minio) |
| Volver a utilizar el proyecto | [Reiniciar sin entrenar](#11-apagado-y-reinicio) · [Resolver un error](#12-solución-de-problemas) |

## **1. Requisitos**

Se necesita Docker Desktop actualizado, conexión a Internet para la instalación y un navegador. Git es opcional. El repositorio incluye los datos y los contenedores instalan Python y sus dependencias. Se puede realizar todo el recorrido desde Finder, Terminal y el navegador.

### **1.1. Entorno de referencia**

El proyecto se desplegó en una **MacBook Neo 2026**, con chip Apple A18 Pro, 8 GB de RAM y macOS 26.3.2. Docker informó 3,825 GiB disponibles. Se utilizaron Docker Engine 29.10.1, Docker Compose v5.8.1 y Git 2.50.1.

### **1.2. Instalar Docker Desktop**

Si Docker Desktop ya está instalado, abrirlo y continuar con la verificación.

1. En el menú Apple, abrir **Acerca de esta Mac** e identificar el chip o procesador.
2. Descargar [Docker Desktop para Mac](https://docs.docker.com/desktop/setup/install/mac-install/) para Apple Silicon o Intel, según corresponda.
3. Abrir `Docker.dmg`, arrastrar Docker a **Aplicaciones** y abrirlo desde allí.
4. Completar la configuración inicial y esperar a que el motor esté disponible.

### **1.3. Verificar Docker**

Pulsar **⌘ + Espacio**, escribir **Terminal** y presionar Enter. Pegar el bloque y ejecutarlo con Enter.

```bash
docker --version
docker compose version
docker info --format 'Docker en ejecución: {{.ServerVersion}}'
```

La última línea debe mostrar la versión del servidor. Los números pueden variar entre equipos.

![Verificación de Docker Engine y Compose en la MacBook Neo](imagenes/MA_docker_version.png)

## **2. Descarga del proyecto**

Elegir **una** de las siguientes opciones.

![Descarga desde GitHub o clonación mediante Git](imagenes/MA_obtener_proyecto.png)

### **2.1. Opción A. Descargar el ZIP**

1. Abrir el [repositorio en GitHub](https://github.com/paolorch/mlops1-emse-fiuba) y seleccionar la rama `main`.
2. Pulsar **Code → Download ZIP** o utilizar la [descarga directa](https://github.com/paolorch/mlops1-emse-fiuba/archive/refs/heads/main.zip).
3. En Finder, localizar la descarga. Si aún es un archivo ZIP, abrirlo con doble clic. Continuar con el apartado 3.1.

![Carpeta descomprimida en Finder con docker-compose.yaml y scripts](imagenes/MA_finder_proyecto.png)

### **2.2. Opción B. Clonar con Git**

En Terminal, ejecutar `git --version`. Si macOS solicita instalar las herramientas de desarrollo, completar la instalación. Para clonar el repositorio en la carpeta personal, ejecutar el bloque y continuar con el apartado 3.2.

```bash
cd "$HOME" &&
git clone https://github.com/paolorch/mlops1-emse-fiuba.git &&
cd mlops1-emse-fiuba
```

Si ya existe una carpeta con ese nombre, conservarla y elegir otra ubicación para la nueva copia.

## **3. Preparación del entorno**

### **3.1. Abrir la carpeta descargada en Terminal**

1. En Finder, abrir la carpeta que contiene `docker-compose.yaml` y `scripts`. Al descargar desde GitHub suele llamarse `mlops1-emse-fiuba-main`. Pulsar **⌘ + ↑** para ver la carpeta desde su directorio superior.
2. En Terminal, escribir `cd` y un espacio, sin pulsar Enter.
3. Arrastrar la **carpeta completa** desde Finder a la ventana de Terminal. Al aparecer la ruta, presionar Enter.

### **3.2. Verificar la ubicación**

```bash
ls docker-compose.yaml scripts/demo.sh
```

Deben aparecer ambos nombres. Si aparece `No such file or directory`, repetir el apartado 3.1. Ejecutar los siguientes comandos desde esta misma carpeta.

### **3.3. Comprobar si hay servicios activos**

Ejecutar `docker ps`. Si esta instalación ya está activa y solo se desea consultar el modelo, [abrir el formulario](#6-formulario-web). Para cambiar de copia, ejecutar `docker compose --profile all down` en la carpeta anterior y volver a la carpeta elegida. Ambas copias utilizan los mismos puertos.

## **4. Despliegue automático**

```bash
sh scripts/demo.sh
```

Mantener abierta la Terminal. El script prepara el archivo `.env`, las imágenes y los datos antes de iniciar los servicios. No hace falta ejecutar `docker compose up` por separado.

![Seis etapas del despliegue y mensaje de cierre](imagenes/MA_despliegue.png)

| Durante la ejecución | Qué comprobar |
|:---|:---|
| **1 y 2** | La primera instalación genera credenciales. En las siguientes aparece `Configuración existente conservada`. La construcción puede reutilizar capas marcadas como `CACHED`. |
| **3 y 4** | Esperar a que aparezca `EMSE verificada` y los servicios indiquen `Healthy`. El inicializador de Airflow termina al completar su tarea. |
| **5** | Anotar el identificador de la línea `Ejecución:`. El mensaje `No paused DAGs were found` puede aparecer si el flujo ya estaba habilitado. Esperar a que `running` cambie a `success`. |
| **6** | Confirmar la coincidencia con MLflow, el código HTTP 200 y el mensaje **Entrenamiento e inferencia verificados.** |

<details>
<summary>Ver el resultado real de una ejecución con configuración existente</summary>

Ejecución `manual__emse_20261214T023015Z_9808`. La versión cambia con cada registro. Una primera instalación puede mostrar la versión 1.

```text
Airflow: success
[6/6] Verificación del modelo y de POST /predict/
MLflow: EMSE-2018 v4 | C16
POST /predict/ | 2 encuestas reales | HTTP 200 | Coincidencia con MLflow v4
Sin clave y clave incorrecta: 403 | Entradas inválidas: 422
Entrenamiento e inferencia verificados.
```

Los códigos 403 y 422 corresponden a las pruebas deliberadas con claves y entradas inválidas. En una consulta válida se espera HTTP 200.

</details>

**Al finalizar**, abrir el [formulario](http://localhost:8800/formulario) si no se abrió automáticamente. Para otra consulta, volver al enlace. Ejecutar `demo.sh` otra vez inicia un nuevo entrenamiento.

## **5. Acceso a los servicios**

Los enlaces abren los servicios en la Mac que ejecuta Docker. Si el script imprime otros puertos, utilizar los que aparecen al final de la Terminal.

| Servicio | Dirección en la Mac | Usuario | Acceso |
|:---|:---|:---|:---|
| Formulario | [localhost:8800/formulario](http://localhost:8800/formulario) | Directo | Ambas modalidades sin ingresar clave |
| Estado de FastAPI | [localhost:8800](http://localhost:8800/) | Directo | Sin clave |
| Swagger | [localhost:8800/docs](http://localhost:8800/docs) | Directo | Para `POST /predict/`, usar `EMSE_API_KEY` |
| Airflow | [localhost:8080](http://localhost:8080/) | `airflow` | Contraseña `_AIRFLOW_WWW_USER_PASSWORD` |
| MLflow | [localhost:5001](http://localhost:5001/) | Directo | Sin usuario ni contraseña en este despliegue |
| MinIO | [localhost:9001](http://localhost:9001/) | `minio` | Contraseña `MINIO_SECRET_ACCESS_KEY` |

### **Dónde encontrar las claves**

1. En la misma Terminal donde se ejecutó el despliegue, abrir el archivo de la instalación con `open -e .env`. Se encuentra junto a `docker-compose.yaml` y puede estar oculto en Finder.
2. En el editor, pulsar **⌘ + F** y buscar el nombre exacto de la variable de la tabla. Por ejemplo, para Swagger buscar `EMSE_API_KEY=`.
3. Copiar **solo el valor a la derecha de `=`**, sin incluir el nombre ni el salto de línea. Cerrar el archivo sin modificarlo. Conservarlo fuera de GitHub y de las capturas.

<details>
<summary>Acceso desde Windows con VS Code remoto y Docker en la Mac</summary>

En la ventana conectada a la Mac, abrir **Explorador → carpeta del proyecto → .env**. También se puede pulsar **Ctrl + P**, escribir `.env` y seleccionar el archivo de la raíz. Usar **Ctrl + F** para buscar y **Ctrl + C** para copiar el valor.

Si la Terminal muestra `Usa la dirección del equipo que ejecuta Docker`, abrir manualmente el navegador. En la misma red local, sustituir `localhost` por la dirección IP de la Mac y conservar el puerto y la ruta de la tabla. La dirección se consulta en la Mac en **Configuración del Sistema → Red → conexión activa → Detalles → TCP/IP**. La copia automática al portapapeles de la Mac no se realiza en esta sesión SSH.

</details>

<details>
<summary>Mapa de accesos y conexiones internas</summary>

![Accesos desde la Mac](imagenes/MA_accesos.png)

| Servicio | Dirección | Credencial de la instalación |
|:---|:---|:---|
| PostgreSQL | `localhost:5432` | Usuario `airflow`, contraseña `PG_PASSWORD`. Bases `airflow` y `mlflow_db`. |
| API S3 de MinIO | [localhost:9000](http://localhost:9000/) | Clave de acceso predeterminada `minio` y secreto `MINIO_SECRET_ACCESS_KEY`. Para explorar archivos usar la consola del puerto 9001. |
| Valkey | `redis:6379` | Acceso interno en Docker. La prueba del apartado 12 se ejecuta desde el contenedor. |

</details>

## **6. Formulario web**

Abrir el [formulario de EMSE](http://localhost:8800/formulario). Las dos modalidades funcionan sin ingresar una clave.

![Consulta de encuestas reales y edición de respuestas](imagenes/MA_formulario.png)

### **6.1. Comprobar dos resultados**

1. Seleccionar **Probar encuestas reales** y pulsar **TEST A**. Confirmar que el contador muestre **69 de 69**.
2. Pulsar **Probar encuesta de TEST**. Leer la versión, la clase y la probabilidad en el panel **Clasificar la respuesta a Q24**.
3. Seleccionar **TEST B** y pulsar de nuevo **Probar encuesta de TEST**.

Resultados obtenidos con la versión 3 en la prueba de referencia.

| Encuesta | Índice original | Respuesta declarada a Q24 | Probabilidad de «Sí» | Clase estimada |
|:---|---:|:---:|---:|:---:|
| TEST A | 37706 | No | 4,23 % | **No** |
| TEST B | 44832 | Sí | 67,67 % | **Sí** |

El umbral de referencia fue **27,70 %**. La primera probabilidad queda por debajo del umbral y la segunda lo supera. La versión del modelo puede variar entre instalaciones.

### **6.2. Ingresar respuestas**

1. Seleccionar **Ingresar respuestas**. Pulsar **TEST A** para cargar un ejemplo editable o completar el cuestionario desde cero.
2. Desplegar una sección, revisar las respuestas y pulsar **Clasificar encuesta**. Si se conserva TEST A sin cambios, la clasificación debe coincidir con la del apartado anterior para la misma versión.
3. Usar **Limpiar** para empezar de nuevo. Los campos vacíos se envían como valores faltantes. Se requiere al menos una respuesta distinta de la edad.

> Q24 pregunta si el estudiante consideró seriamente intentar suicidarse durante los doce meses previos a la encuesta. El porcentaje estima la probabilidad de que haya respondido «Sí». Carece de valor diagnóstico y no predice intentos futuros.

## **7. Consultas mediante Swagger**

1. Abrir [Swagger](http://localhost:8800/docs) y pulsar **Authorize**. La documentación se puede consultar sin clave.
2. Para ejecutar **POST /predict/**, buscar `EMSE_API_KEY` en el [archivo .env de la instalación](#dónde-encontrar-las-claves). Si el script confirmó **Clave copiada** y el portapapeles conserva el valor, se puede pegar directamente.
3. Pegar la clave en **Value** con **⌘ + V** en macOS o **Ctrl + V** en Windows. Pulsar **Authorize → Close**.
4. Desplegar **POST /predict/**, pulsar **Try it out**, conservar el ejemplo **Estudiante real de TEST** y pulsar **Execute**.
5. Bajar hasta **Server response** y verificar **Code 200**. En **Response body**, comparar `clase`, `probabilidad` y `version_modelo` con TEST A. El decimal `0.042349` equivale al 4,23 %. El bloque **Example Value** es ilustrativo.

Para volver a copiar la clave desde una sesión local en la Mac, ejecutar `sh scripts/abrir_formulario.sh`. También abre el formulario.

<details>
<summary>Ver el ejemplo de entrada y la respuesta obtenida</summary>

![Ejemplo de TEST en Swagger](imagenes/manual/swagger_ejemplo.webp)

![Código 200, clase No y versión del modelo en Server response](imagenes/manual/swagger_respuesta.webp)

</details>

El bloque **Curl** de Swagger contiene la clave de autorización. Omitirlo al compartir resultados.

<details>
<summary>Verificar la API y el formulario desde Terminal</summary>

```bash
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_api.py &&
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_formulario.py
```

La primera prueba compara dos encuestas con MLflow. La segunda comprueba ambas modalidades del formulario. Los códigos 403 y 422 son esperados en estas pruebas de rechazo. El mensaje final es `Formulario y predicciones verificados.`.

</details>

## **8. Orquestación con Apache Airflow**

1. Abrir [Airflow](http://localhost:8080/), ingresar el usuario `airflow` y pegar como contraseña el valor de `_AIRFLOW_WWW_USER_PASSWORD` del [archivo .env](#dónde-encontrar-las-claves). Iniciar sesión.
2. Seleccionar **Dags → emse_entrenamiento → Runs** y abrir la ejecución indicada en la Terminal. Si la interfaz muestra la fecha, seleccionar la más reciente y comprobar el identificador en **Details**.
3. En **Task Instances**, verificar que las seis tareas estén en `success`, desde `validar_fuente` hasta `registrar_modelo`.

Las capturas de Airflow, MLflow y MinIO corresponden al registro de la versión 3. Seguir el identificador de la propia Terminal, aunque la fecha o la versión sean distintas.

![Seis tareas completadas en la ejecución de referencia](imagenes/manual/airflow_tareas.webp)

Para entrenar otra versión, abrir el DAG habilitado, pulsar **Trigger** y confirmar. Esperar a que termine antes de comprobar el nuevo registro. Este paso es opcional.

## **9. Experimentos y modelos en MLflow**

1. Abrir [MLflow](http://localhost:5001/) sin ingresar credenciales. En **Model training → Experiments → EMSE-2018 → Runs**, seleccionar el nombre de la ejecución de Airflow para revisar las métricas.
2. En el menú lateral, abrir **Model registry → EMSE-2018** (la pestaña **Models** del experimento puede estar vacía) y localizar la versión con el alias `@candidato`. Una instalación nueva puede mostrar únicamente la versión 1.
3. Comprobar que la etiqueta `airflow_run_id` coincide con la ejecución de Airflow. Consultar TEST A y comparar la versión del formulario con la del registro.

![Alias candidato en el registro de MLflow](imagenes/manual/mlflow_alias.webp)

<details>
<summary>Ver métricas y versiones de la ejecución de referencia</summary>

![Métricas del experimento EMSE](imagenes/manual/mlflow_experimento.webp)

![Versiones registradas y etiquetas de Airflow](imagenes/manual/mlflow_versiones.webp)

</details>

## **10. Almacenamiento en MinIO**

Abrir [MinIO](http://localhost:9001/), ingresar el usuario `minio` y pegar como contraseña el valor de `MINIO_SECRET_ACCESS_KEY` del [archivo .env](#dónde-encontrar-las-claves). Iniciar sesión y seleccionar **Object Browser**.

| Ubicación | Contenido |
|:---|:---|
| **data → emse → 2018 → raw** | Archivo original `EMSE_DatosAbiertos.csv` |
| **data → emse → 2018 → ejecuciones** | Seleccionar el identificador de Airflow y abrir **modelo** para consultar el archivo entrenado, el ajuste, la evaluación y los umbrales. |
| **mlflow** | Artefactos organizados por experimento e identificador interno de MLflow. |

![Archivos del entrenamiento en la carpeta modelo](imagenes/manual/minio_modelo.webp)

<details>
<summary>Ver los directorios del experimento en el bucket mlflow</summary>

![Carpetas correspondientes a las ejecuciones de MLflow](imagenes/manual/minio_mlflow.webp)

</details>

## **11. Apagado y reinicio**

### **11.1. Cerrar los servicios**

En la carpeta donde se ejecutó `demo.sh`, detener los contenedores y comprobar que la lista del proyecto quede vacía.

```bash
docker compose --profile all down &&
docker compose --profile all ps -a
```

Conservar la carpeta original, el archivo `.env` y los volúmenes de Docker. **La opción `-v` elimina los volúmenes del proyecto**, incluido el historial de PostgreSQL y los modelos de MinIO.

### **11.2. Recuperar el modelo sin volver a entrenar**

Con las imágenes y los datos conservados, abrir Docker Desktop, volver a la misma carpeta y ejecutar el bloque completo. La verificación recupera el modelo registrado sin repetir el entrenamiento.

```bash
docker compose --profile all up -d --no-build --wait --wait-timeout 600 \
  s3 postgres redis airflow-apiserver airflow-scheduler airflow-worker \
  airflow-dag-processor airflow-triggerer mlflow fastapi &&
docker compose --profile all exec -T fastapi python - < scripts/verificar_api.py &&
sh scripts/abrir_formulario.sh
```

Al finalizar, verificar el mensaje de coincidencia con MLflow y volver a [consultar TEST A](http://localhost:8800/formulario).

## **12. Solución de problemas**

| Situación | Acción |
|:---|:---|
| Docker no responde | Abrir Docker Desktop y repetir el apartado 1.3. |
| No se encuentra el script | Repetir el apartado 3.1 y verificar los dos archivos. |
| Puerto ocupado | Revisar `docker ps`. Comprobar los puertos 5001, 5432, 8080, 8800, 9000 y 9001. |
| Falta configurar el entorno | Para una primera instalación, ejecutar `sh scripts/demo.sh` desde la carpeta raíz. |
| Airflow indica un error | Seleccionar la ejecución actual y abrir **Logs** en la primera tarea con estado `failed`. El panel general incluye errores anteriores. |
| Una tarea termina con SIGKILL | Revisar `docker stats --no-stream` y la memoria disponible para Docker. |
| Swagger devuelve 403 o 422 | Para 403, volver a autorizar con la clave local. Para 422, restaurar el ejemplo de TEST y revisar los campos. |
| La API devuelve 503 | Verificar MLflow, MinIO y el estado de la tarea `registrar_modelo`. |
| La [API](http://localhost:8800/) muestra `version_en_memoria` en null | Realizar una primera consulta válida y actualizar la página. |

<details>
<summary>Comprobar los contenedores, PostgreSQL y Valkey</summary>

```bash
docker compose --profile all ps -a
docker compose --profile all exec -T postgres \
  sh -c 'psql -U "$POSTGRES_USER" -d postgres -c "\l"'
docker compose --profile all exec -T redis valkey-cli ping
```

Los servicios principales deben figurar como `healthy`. Un inicializador que terminó con `Exited (0)` completó su tarea. PostgreSQL debe listar `airflow` y `mlflow_db`. Valkey debe responder `PONG`.

</details>
