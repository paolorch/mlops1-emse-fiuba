[Inicio](../README.md) · [Documentación técnica](DOCUMENTACION_TECNICA.md)

# **Manual de instalación y uso**

**EMSE Argentina 2018 · Operaciones de Aprendizaje Automático I**<br>
Facultad de Ingeniería de la Universidad de Buenos Aires · CEIA<br>
**Alumno** André Paolo Rojas Chacón · **Docente** Facundo Adrián Lucianna

Esta guía permite desplegar EMSE Argentina 2018 con Docker, entrenar el modelo y consultar dos encuestas reales desde el navegador. También explica cómo verificar el entrenamiento en Airflow, identificar la versión registrada en MLflow y localizar los archivos en MinIO.

| Punto de partida | Siguiente paso |
|:---|:---|
| Primera instalación | [Verificar Docker](#13-verificar-docker) y [obtener el proyecto](#2-descarga-del-proyecto) |
| Proyecto descargado | [Abrir la carpeta](#3-preparación-del-entorno) y [ejecutar el despliegue](#4-despliegue-automático) |
| Servicios activos | [Consultar el formulario](#6-formulario-web) o [probar Swagger](#7-consultas-mediante-swagger) |
| Revisar el entrenamiento | [Accesos y credenciales](#5-acceso-a-los-servicios) · [Airflow](#8-orquestación-con-apache-airflow) · [MLflow](#9-experimentos-y-modelos-en-mlflow) · [MinIO](#10-almacenamiento-en-minio) |
| Volver a utilizar el proyecto | [Reiniciar sin entrenar](#11-apagado-y-reinicio) · [Resolver un error](#12-solución-de-problemas) |

## **1. Requisitos**

Para ejecutar el proyecto se necesita Docker con Compose, una terminal con `sh`, un navegador y conexión a Internet durante la instalación. El repositorio incluye los datos de EMSE. Python y las dependencias se instalan en los contenedores. Git es opcional si se descarga el ZIP.

### **1.1. Entorno de referencia**

El equipo de referencia fue una **MacBook Neo 2026** con chip Apple A18 Pro, 8 GB de RAM y macOS 26.3.2. Docker informó 3,825 GiB de memoria disponible. Se utilizaron Docker Engine 29.10.1, Docker Compose v5.8.1 y Git 2.50.1.

Las pruebas de despliegue y las capturas de instalación corresponden a macOS. Las indicaciones para Windows con WSL 2 y Linux se incluyen como referencia.

### **1.2. Preparar Docker y abrir la terminal**

Si Docker ya está instalado, iniciarlo y abrir la terminal indicada para el sistema operativo. Usar esa misma terminal durante todo el recorrido.

| Sistema | Preparación | Terminal |
|:---|:---|:---|
| **macOS** | Descargar [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/) para el procesador del equipo. Abrir `Docker.dmg`, arrastrar Docker a **Aplicaciones** e iniciarlo. | Pulsar **⌘ + Espacio**, escribir **Terminal** y presionar Enter. |
| **Windows** | Instalar [Docker Desktop con WSL 2](https://docs.docker.com/desktop/setup/install/windows-install/). En **Settings → Resources → WSL Integration**, [habilitar la integración](https://docs.docker.com/desktop/features/wsl/) con la distribución instalada. | Abrir la distribución desde Inicio, por ejemplo **Ubuntu**. Ejecutar allí los comandos con `sh`. |
| **Linux** | Instalar [Docker Engine](https://docs.docker.com/engine/install/) y el [complemento de Compose](https://docs.docker.com/compose/install/linux/). Comprobar que el usuario tenga acceso a Docker. | Abrir la terminal de la distribución. |

### **1.3. Verificar Docker**

Si se utiliza Docker Desktop, abrir **Containers** y esperar a que aparezca **Engine running** en la esquina inferior izquierda. Es normal que la lista esté vacía antes del primer despliegue.

![Docker Desktop en macOS con el motor activo y la lista de contenedores vacía](imagenes/MA_docker_desktop.png)

Desde cualquier carpeta, ejecutar en la terminal los tres comandos siguientes.

```bash
docker --version
docker compose version
docker info --format 'Docker en ejecución: {{.ServerVersion}}'
```

Los dos primeros comandos muestran las versiones del cliente y de Compose. La última línea debe mostrar **Docker en ejecución** seguido de la versión del servidor. Continuar solo si aparece el número de versión y el comando finaliza sin errores.

![Verificación de Docker y Compose en macOS](imagenes/MA_docker_version.png)

<details>
<summary>La terminal muestra «Cannot connect to the Docker daemon»</summary>

![El cliente y Compose responden, pero la terminal no logra conectarse al motor](imagenes/MA_docker_conexion.png)

Comprobar que Docker esté iniciado y repetir el último comando. Si el error persiste, ejecutar `docker context ls` para identificar el contexto activo, marcado con un asterisco. En Docker Desktop, reiniciar el motor desde **Troubleshoot → Restart Docker Desktop** si no hay otros servicios en uso. Repetir la verificación antes de continuar.

</details>

## **2. Descarga del proyecto**

Elegir una sola opción. El esquema ilustra las dos rutas en macOS. Las instrucciones para cada sistema se detallan en el apartado 3.

![Descarga desde GitHub o clonación mediante Git](imagenes/MA_obtener_proyecto.png)

### **2.1. Opción A. Descargar el ZIP**

1. Abrir el [repositorio en GitHub](https://github.com/paolorch/mlops1-emse-fiuba) y comprobar que esté seleccionada la rama `main`.
2. Pulsar el botón verde **Code**, a la derecha de **Go to file**, y seleccionar **Download ZIP**. También se puede usar la [descarga directa](https://github.com/paolorch/mlops1-emse-fiuba/archive/refs/heads/main.zip).

![Repositorio público en GitHub con la rama main seleccionada y el botón verde Code](imagenes/MA_github.png)

3. Localizar el archivo descargado y extraerlo en una carpeta nueva. Si el navegador ya lo descomprimió, abrir la carpeta resultante. Si hay una copia anterior, conservarla por separado. En Windows, copiar la carpeta extraída al directorio personal de la distribución WSL desde **Explorador de archivos → Linux**.
4. Localizar la carpeta que contiene `docker-compose.yaml` y `scripts`. Suele llamarse `mlops1-emse-fiuba-main`. Continuar en el [apartado 3.1](#31-abrir-la-carpeta-descargada).

![Carpeta del proyecto descomprimida en Finder, macOS](imagenes/MA_finder_proyecto.png)

### **2.2. Opción B. Clonar con Git**

Ejecutar `git --version`. Si el comando muestra una versión, clonar el proyecto desde la terminal del apartado 1.2. Si Git no está instalado, se puede usar la opción A.

```bash
cd "$HOME" &&
git clone https://github.com/paolorch/mlops1-emse-fiuba.git &&
cd mlops1-emse-fiuba
```

Si ya existe una carpeta con ese nombre, conservarla y elegir otro directorio para la descarga. Una vez dentro del repositorio, pasar directamente al [apartado 3.2](#32-verificar-la-ubicación).

## **3. Preparación del entorno**

### **3.1. Abrir la carpeta descargada**

Este paso corresponde a la descarga del ZIP. Usar la ubicación real de la carpeta, que puede variar según el navegador.

| Sistema | Cómo entrar en la carpeta |
|:---|:---|
| **macOS** | Si Finder muestra el contenido del proyecto, pulsar **⌘ + ↑** para ver la carpeta que lo contiene. En Terminal, escribir `cd` seguido de un espacio, arrastrar la carpeta completa a la ventana y pulsar Enter. |
| **Windows con WSL 2** | Si se copió la carpeta al directorio personal de la distribución, ejecutar `cd "$HOME/mlops1-emse-fiuba-main"` en la terminal de esa distribución. Ajustar el nombre si cambió al extraer el ZIP. |
| **Linux** | Abrir la carpeta en el administrador de archivos y elegir **Abrir en una terminal** si está disponible. También se puede usar `cd` seguido de la ruta de la carpeta entre comillas. |

### **3.2. Verificar la ubicación**

```bash
pwd
ls docker-compose.yaml scripts/demo.sh
```

El comando `pwd` muestra la ubicación actual. La ruta depende de dónde se guardó el proyecto. El comando `ls` debe mostrar ambos archivos.

![Comprobación de la carpeta y de los dos archivos en la terminal de macOS](imagenes/MA_terminal_proyecto.png)

Si aparece `No such file or directory`, repetir el apartado 3.1. Ejecutar los siguientes comandos desde esta misma carpeta.

### **3.3. Comprobar si hay servicios activos**

En una primera instalación, continuar con el apartado 4. Si ya se ejecutó EMSE en este equipo, revisar los proyectos existentes.

```bash
docker compose ls --all
```

Si EMSE está en ejecución y solo se desea consultar el modelo, [abrir el formulario](#6-formulario-web). Para usar otra copia, [cerrar los servicios](#111-cerrar-los-servicios) desde la carpeta anterior y volver a la nueva. Ambas copias utilizan los mismos nombres de contenedor y puertos. Si se desea conservar los datos de una instalación anterior, guardar también su archivo `.env`. Una copia con credenciales nuevas puede fallar al conectarse a una base de datos existente.

## **4. Despliegue automático**

Desde la carpeta que se verificó en el apartado 3.2, ejecutar un único comando.

```bash
sh scripts/demo.sh
```

Mantener la terminal abierta hasta que aparezca **Entrenamiento e inferencia verificados.** El proceso puede tardar varios minutos. No hace falta crear las claves, cargar los datos ni iniciar los servicios por separado.

![Seis etapas del despliegue automático](imagenes/MA_despliegue.png)

### **4.1. Configuración y construcción de imágenes**

En la primera ejecución, el mensaje `Configuración generada correctamente.` indica que se creó el archivo `.env` con las credenciales de la instalación. Conservarlo en la carpeta del proyecto.

Docker prepara las imágenes de los servicios. Las líneas con `CACHED` indican que se reutilizaron partes de una construcción anterior. En la prueba de referencia, la construcción terminó en 169 segundos. El tiempo depende del equipo, de la conexión y de las imágenes disponibles.

<details>
<summary>Ver la configuración y la construcción en la terminal</summary>

![Etapas 1 y 2 con la configuración generada y la construcción finalizada](imagenes/MA_construccion.png)

</details>

<details>
<summary>Seguir el inicio de los contenedores en Docker Desktop</summary>

En **Containers**, pulsar la flecha a la izquierda del nombre del proyecto para ver los contenedores agrupados. La fila del proyecto puede aparecer mientras los servicios aún están iniciándose. La terminal indica cuándo termina la verificación.

![Proyecto agrupado en Docker Desktop durante el inicio](imagenes/MA_contenedores.png)

</details>

### **4.2. Carga de la encuesta e inicio de los servicios**

En la etapa **3/6**, el script prepara los espacios de almacenamiento de MinIO, denominados *buckets*. El bucket `data` contiene la encuesta y los archivos del entrenamiento. El bucket `mlflow` almacena los artefactos de los modelos registrados.

El mensaje **EMSE verificada** confirma que el archivo almacenado coincide con el original. A continuación se muestra su huella SHA-256.

En la etapa **4/6**, esperar a que los servicios indiquen `Healthy`. El contenedor `airflow-init` termina después de inicializar Airflow. Es normal que figure como `Exited` si la inicialización concluyó correctamente y el script avanza a la etapa 5.

![Creación de los volúmenes, carga de la encuesta en MinIO e inicio de los servicios](imagenes/MA_servicios.png)

### **4.3. Entrenamiento y verificación del modelo**

En la etapa **5/6**, el script inicia el flujo `emse_entrenamiento` en Airflow. **Anotar el identificador que aparece junto a `Ejecución:`**. Permite localizar el mismo entrenamiento en Airflow, MLflow y MinIO.

La ejecución puede pasar de `queued` (en espera) a `running` (en curso). La terminal consulta el estado periódicamente, por lo que es normal ver varias líneas con `Airflow: running`. Esperar hasta que aparezca `Airflow: success`.

En la etapa **6/6**, el script compara las respuestas de FastAPI para dos encuestas reales con las del modelo registrado en MLflow.

![Airflow finalizado, modelo registrado, respuestas de la API y enlaces de acceso](imagenes/MA_verificacion.png)

| Resultado de la prueba | Interpretación |
|:---|:---|
| `MLflow: EMSE-2018 v1 \| C16` | Se registró la primera versión del modelo en esta instalación con la configuración C16. El número de versión puede variar. |
| `HTTP 200` y `Coincidencia con MLflow v1` | Las dos consultas válidas devolvieron los mismos resultados que el modelo registrado. |
| `403` y `422` | El script también comprueba que la API rechace solicitudes sin clave o con clave incorrecta (403) y entradas inválidas (422). Estos códigos son esperados durante la prueba. |

### **4.4. Apertura automática del formulario**

Al concluir la verificación, el script muestra las direcciones de acceso. En una sesión local de macOS, abre el formulario en el navegador y copia al portapapeles la clave para [Swagger](#7-consultas-mediante-swagger). Si el navegador no se abre, ingresar en [http://localhost:8800/formulario](http://localhost:8800/formulario) desde el equipo que ejecuta Docker.

![Formulario de EMSE abierto con TEST A y las 69 respuestas cargadas](imagenes/MA_apertura.png)

La página se abre con **Probar encuestas reales** y **TEST A** seleccionados. El contador **69 de 69** indica que se cargaron todas las respuestas. Para obtener la clasificación, seguir el [apartado 6](#6-formulario-web). Ninguna de las dos modalidades del formulario requiere ingresar una clave.

**Para volver a consultar el modelo**, abrir el mismo enlace mientras los servicios estén activos. Ejecutar de nuevo `sh scripts/demo.sh` inicia otro entrenamiento.

## **5. Acceso a los servicios**

Abrir estos enlaces en el navegador del equipo que ejecuta Docker. Si el script muestra otros puertos al finalizar, utilizar los que figuran en la terminal.

| Servicio | Dirección local | Usuario | Acceso |
|:---|:---|:---|:---|
| Formulario | [localhost:8800/formulario](http://localhost:8800/formulario) | Directo | Ambas modalidades sin ingresar clave |
| Estado de FastAPI | [localhost:8800](http://localhost:8800/) | Directo | Sin clave |
| Swagger | [localhost:8800/docs](http://localhost:8800/docs) | Directo | Para `POST /predict/`, usar `EMSE_API_KEY` |
| Airflow | [localhost:8080](http://localhost:8080/) | `airflow` | Contraseña `_AIRFLOW_WWW_USER_PASSWORD` |
| MLflow | [localhost:5001](http://localhost:5001/) | Directo | Sin usuario ni contraseña en este despliegue |
| MinIO | [localhost:9001](http://localhost:9001/) | `minio` | Contraseña `MINIO_SECRET_ACCESS_KEY` |

### **Dónde encontrar las claves**

El primer despliegue crea el archivo `.env` en la carpeta del proyecto, junto a `docker-compose.yaml`. Cada instalación genera sus propias claves.

1. Abrir el archivo con un editor de texto. En macOS se puede ejecutar `open -e .env` desde la carpeta del proyecto. En Windows con WSL 2, ejecutar `explorer.exe .` y abrir `.env` con el Bloc de notas. En Linux, activar la vista de archivos ocultos en el administrador de archivos.
2. Buscar la variable indicada en la tabla y copiar solo el valor a la derecha del signo `=`. Para Swagger, buscar `EMSE_API_KEY=`.
3. Cerrar el archivo sin modificarlo. Conservarlo junto al proyecto y excluirlo de las capturas y de GitHub.

<details>
<summary>Acceso desde Windows con VS Code remoto y Docker en la Mac</summary>

En la ventana conectada a la Mac, abrir **Explorador → carpeta del proyecto → .env**. También se puede pulsar **Ctrl + P**, escribir `.env` y seleccionar el archivo de la raíz. Usar **Ctrl + F** para buscar y **Ctrl + C** para copiar el valor.

Si la terminal muestra `Usa la dirección del equipo que ejecuta Docker`, abrir manualmente el navegador. En la misma red local, sustituir `localhost` por la dirección IP de la Mac y conservar el puerto y la ruta de la tabla. La dirección se consulta en la Mac en **Configuración del Sistema → Red → conexión activa → Detalles → TCP/IP**. La copia automática al portapapeles de la Mac no se realiza en esta sesión SSH.

</details>

<details>
<summary>Mapa de accesos y conexiones internas</summary>

![Accesos desde el equipo que ejecuta Docker](imagenes/MA_accesos.png)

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

1. En **Probar encuestas reales**, seleccionar **TEST A**. Comprobar que aparezcan el índice **37706** y el contador **69 de 69**. El mensaje **Esperando consulta** indica que las respuestas están cargadas y aún falta solicitar la clasificación.
2. Pulsar **Probar encuesta de TEST**. En el panel **Clasificar la respuesta a Q24**, leer la versión del modelo, la respuesta estimada, la probabilidad de «Sí» y el umbral.
3. Seleccionar **TEST B**. Comprobar que el índice cambie a **44832** y volver a pulsar **Probar encuesta de TEST**.

En la instalación realizada desde el ZIP, el formulario utilizó **EMSE-2018, versión 1**, con el alias `@candidato`.

| Encuesta | Índice original | Probabilidad de «Sí» en Q24 | Umbral | Respuesta estimada |
|:---|---:|---:|---:|:---:|
| TEST A | 37706 | 4,23 % | 27,70 % | **No** |
| TEST B | 44832 | 67,67 % | 27,70 % | **Sí** |

En TEST A, la probabilidad queda por debajo del umbral. En TEST B, lo supera. La versión del modelo puede variar entre instalaciones.

> Q24 pregunta si el estudiante consideró seriamente intentar suicidarse durante los doce meses previos a la encuesta. El porcentaje estima la probabilidad de que haya respondido «Sí». Carece de valor diagnóstico y no predice intentos futuros.

<details>
<summary>Ver la pantalla antes de realizar la consulta</summary>

![TEST A con 69 respuestas cargadas y el mensaje Esperando consulta](imagenes/MA_test_inicio.png)

</details>

**TEST A · Resultado de la consulta**

![Modelo v1, TEST A, respuesta estimada No con una probabilidad de Sí del 4,23 %](imagenes/MA_test_a.png)

<details>
<summary>Ver el resultado de TEST B con el mismo modelo</summary>

![Modelo v1, TEST B, respuesta estimada Sí con una probabilidad del 67,67 %](imagenes/MA_test_b.png)

</details>

### **6.2. Ingresar respuestas**

Seleccionar **Ingresar respuestas**. El formulario muestra **Registro en blanco** y el contador **0 de 69**. Se puede transcribir una encuesta o cargar **TEST A** o **TEST B** para editar sus respuestas.

![Formulario en blanco con el contador en 0 de 69](imagenes/MA_en_blanco.png)

1. Pulsar el título de una sección para desplegar sus preguntas. Cada sección indica cuántas respuestas se han completado.
2. Elegir una opción de la lista o escribir el valor en la unidad indicada. La estatura se expresa en metros y el peso en kilogramos. Los campos vacíos se envían como valores nulos.
3. Pulsar **Clasificar encuesta** y consultar el resultado en el panel derecho. Para comenzar otra encuesta desde cero, pulsar **Limpiar**.

<details>
<summary>Cómo interpretar las opciones de respuesta</summary>

En **Alcohol y otras sustancias**, la pregunta Q35 permite distinguir entre **Sin respuesta** y **1 · 0 días**. La primera opción indica que falta el dato. La segunda registra una respuesta válida. El número anterior al punto es el código de la opción.

![Lista de Q35 con Sin respuesta marcada y la opción 3 a 5 días resaltada](imagenes/MA_opciones_q35.png)

</details>

<details>
<summary>Qué ocurre si se intenta clasificar una encuesta vacía</summary>

El formulario requiere al menos una respuesta distinta de la edad. Si el registro está vacío o solo contiene la edad, se muestra un aviso y la consulta se detiene antes de enviarse a la API.

![Aviso del formulario al intentar clasificar un registro vacío](imagenes/MA_validacion.png)

</details>

<details>
<summary>Comprobar que ambas modalidades devuelven el mismo resultado</summary>

Pulsar **TEST A** y luego **Clasificar encuesta** sin editar las respuestas. En la prueba con la versión 1, ambas modalidades mostraron **No**, con una probabilidad de «Sí» del **4,23 %** y un umbral del **27,70 %**.

![Resultado de TEST A en la modalidad Ingresar respuestas](imagenes/MA_editable_a.png)

</details>

### **6.3. Clasificar una encuesta con respuestas faltantes**

1. En **Ingresar respuestas**, cargar **TEST B**. En **Perfil y alimentación**, seleccionar **Sin respuesta** en Q3 y borrar los valores de Q4 y Q5.
2. Comprobar que aparezcan **Registro editado**, **66 de 69** en el contador general y **4 / 7** en la sección.
3. Pulsar **Clasificar encuesta** y comparar el resultado con el de TEST B completo.

Con el modelo v1, la probabilidad estimada de «Sí» en Q24 pasó del **67,67 %** al **72,86 %**. Ambas estimaciones superaron el umbral del **27,70 %**, por lo que la clasificación se mantuvo en **Sí**. Esta prueba muestra cómo consultar el modelo cuando faltan el grado escolar, la estatura y el peso.

![TEST B editado con 66 respuestas y resultado del modelo v1](imagenes/MA_test_b_incompleto.png)

## **7. Consultas mediante Swagger**

### **7.1. Acceder a la API**

Pulsar **Documentación de la API** en la parte superior del formulario o abrir [Swagger](http://localhost:8800/docs). La operación `GET /` permite consultar el estado del servicio sin clave. Para clasificar una encuesta desde `POST /predict/` se requiere autorización.

![Página de Swagger con las dos operaciones y el botón Authorize](imagenes/MA_swagger_inicio.png)

### **7.2. Obtener la clave de esta instalación**

La clave se guarda en `EMSE_API_KEY` dentro del [archivo .env](#dónde-encontrar-las-claves) de la carpeta donde se ejecutó el despliegue. Copiar únicamente el valor situado a la derecha de `=`.

En una sesión local de macOS, el despliegue copia la clave al portapapeles. Para recuperarla y abrir el formulario sin repetir el entrenamiento, ejecutar desde la carpeta del proyecto el siguiente comando.

```bash
sh scripts/abrir_formulario.sh
```

![La terminal muestra los enlaces de acceso y cómo pegar la clave sin revelar su valor](imagenes/MA_swagger_clave.png)

### **7.3. Autorizar y ejecutar la consulta**

> **Importante.** Si después de ejecutar el script se copió otro texto, incluso un enlace o un comando, ese contenido reemplazó la clave en el portapapeles. En macOS, volver a ejecutar `sh scripts/abrir_formulario.sh` y pasar directamente a la pestaña de Swagger sin copiar nada más. También se puede recuperar la clave desde `EMSE_API_KEY` en el archivo `.env`.

1. Pulsar **Authorize**. Si aparece **Authorized** y se desea reemplazar una clave incorrecta, pulsar **Logout**.
2. En **APIKeyHeader (apiKey)**, pegar únicamente la clave en **Value** con **⌘ + V** en macOS o **Ctrl + V** en Windows y Linux. Pulsar **Authorize** y luego **Close**.

![Campo Value donde se pega la clave](imagenes/MA_swagger_authorize.png)

<details>
<summary>¿Qué significa Authorized?</summary>

Swagger tiene una clave configurada para enviarla en el encabezado `api-key`. La API comprueba su validez al recibir la solicitud.

![Swagger muestra Authorized con el valor oculto](imagenes/MA_swagger_autorizado.png)

</details>

Desplegar **POST /predict/** y pulsar **Try it out**. Conservar el ejemplo **Estudiante real de TEST** sin editar y pulsar **Execute**.

<details>
<summary>Ver el ejemplo de entrada con las respuestas de TEST A</summary>

![Cuerpo de la solicitud con el ejemplo Estudiante real de TEST](imagenes/MA_swagger_ejemplo.png)

</details>

### **7.4. Identificar la respuesta del modelo**

Debajo de **Request URL**, localizar **Server response**. Comprobar que **Code** indique **200** y leer el primer bloque **Response body**. En esta prueba, la versión 1 devolvió `"clase": "No"`, con una probabilidad de «Sí» del **4,23 %** y un umbral del **27,70 %**. El resultado coincide con TEST A en el formulario.

El bloque inferior **Responses → Example Value** ilustra el formato de la respuesta. Allí, `"clase": "string"` indica que el campo contiene texto. Para consultar el resultado de cada ejecución, usar siempre **Server response → Response body**.

![Respuesta real en la parte superior y ejemplo del formato en la parte inferior](imagenes/MA_swagger_respuesta.png)

> Al compartir una captura, excluir el bloque **Curl**, que contiene la clave de autorización.

<details>
<summary>Verificar la API y el formulario desde la terminal</summary>

```bash
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_api.py &&
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_formulario.py
```

La primera prueba compara dos encuestas con MLflow. La segunda comprueba ambas modalidades del formulario. Los códigos 403 y 422 son esperados en estas pruebas de rechazo. El mensaje final es `Formulario y predicciones verificados.`

</details>

## **8. Orquestación con Apache Airflow**

### **8.1. Iniciar sesión**

1. Abrir [Airflow](http://localhost:8080/) y escribir `airflow` en **Username**.
2. En el [archivo .env](#dónde-encontrar-las-claves) de la carpeta desde la que se ejecutó el despliegue, buscar `_AIRFLOW_WWW_USER_PASSWORD` y copiar únicamente el valor que aparece después de `=`.
3. Pegarlo en **Password** y pulsar **Sign In**.

![Acceso a Airflow con el usuario airflow](imagenes/MA_airflow_login.png)

### **8.2. Comprobar el entrenamiento**

En **Home**, la sección **Health** muestra en verde los cuatro componentes de Airflow. En **History**, elegir un período que incluya el despliegue. La captura muestra una ejecución completada en **Dag Runs** y seis tareas correctas en **Task Instances**, todas con estado **Success**.

![Historial de las últimas 24 horas con una ejecución y seis tareas completadas](imagenes/MA_airflow_home.png)

### **8.3. Localizar la ejecución del despliegue**

En el menú izquierdo, abrir [Dags](http://localhost:8080/dags). En la tarjeta **emse_entrenamiento**, pulsar la fecha de **Latest Run**. La marca verde indica que la última ejecución terminó correctamente. El botón **Trigger** inicia otra ejecución.

![DAG emse_entrenamiento con la fecha de la última ejecución](imagenes/MA_airflow_dags.png)

Comparar el identificador que figura después de `/runs/` en la dirección del navegador con el que mostró la terminal en el paso **[5/6]**. Si hubo entrenamientos posteriores, volver a **Dags**, abrir **Runs** y seleccionar la ejecución correspondiente.

En **Task Instances**, comprobar que las seis filas indiquen **success** en la columna **State**. En esta prueba, las seis tareas finalizaron en el primer intento y el DAG tardó **2 minutos y 18 segundos**. El tipo de ejecución figura como **manual** porque el script inició el entrenamiento sin esperar una programación horaria.

![Detalle de la ejecución con las seis tareas en estado success](imagenes/MA_airflow_tareas.png)

### **8.4. Revisar el flujo y los registros**

En la esquina superior izquierda del panel, pulsar el ícono de **nodos conectados**, junto al de la cuadrícula. En esta captura, el flujo se lee de abajo hacia arriba. Comienza con `validar_fuente`, continúa con la preparación de los datos, la búsqueda de modelos, el entrenamiento y la evaluación, y termina con `registrar_modelo`.

Seleccionar una tarea, por ejemplo `preparar_particiones`, para consultar su estado, duración y mensajes de ejecución en el panel derecho.

![Grafo de las seis tareas y registro de preparar_particiones](imagenes/MA_airflow_grafo.png)

Para entrenar otra versión, abrir el DAG habilitado, pulsar **Trigger** y confirmar. Esperar a que termine antes de comprobar el nuevo registro. Este paso es opcional.

## **9. Experimentos y modelos en MLflow**

### **9.1. Abrir el experimento**

Abrir [MLflow](http://localhost:5001/) sin ingresar credenciales. En **Recent Experiments**, seleccionar **EMSE-2018**. Si el experimento no aparece en esa lista, abrir **Model training → Experiments** y buscarlo por nombre.

![Acceso a EMSE-2018 desde Recent Experiments](imagenes/MA_mlflow_inicio.png)

### **9.2. Consultar las ejecuciones**

En **Runs**, localizar la fila cuyo nombre comienza con `manual__emse_`. En esta prueba, la columna **Models** muestra **EMSE-2018 v1**, la misma versión que devolvió el formulario.

![Ejecución principal con el modelo EMSE-2018 v1](imagenes/MA_mlflow_runs.png)

Pulsar **+** junto al nombre para desplegar los candidatos. El contador **17 matching runs** incluye la ejecución principal y las 16 configuraciones evaluadas durante un único entrenamiento de Airflow.

![Configuraciones evaluadas agrupadas bajo la ejecución principal](imagenes/MA_mlflow_candidatos.png)

### **9.3. Comprobar las métricas**

Pulsar el nombre azul de la ejecución principal. En **Overview**, comprobar que el título coincida con el identificador del paso **[5/6]** de la terminal. En **About this run**, verificar el estado **Finished** y localizar **Experiment ID** y **Run ID**. Ambos permiten encontrar los archivos en MinIO.

![Ejecución principal finalizada con 19 métricas y sus identificadores](imagenes/MA_mlflow_metricas.png)

En **Search metrics**, escribir `test_` para consultar los resultados sobre el conjunto de prueba. En esta ejecución, `test_ROC_AUC` fue **0,8329** y `test_Recall` fue **0,6574**. Para comparar el umbral con el formulario, buscar `final_Umbral_calibrado`. Su valor, **0,27696**, equivale al **27,70 %** que muestra la web.

Para revisar los parámetros de una configuración, volver a **Runs**, desplegar la ejecución principal y seleccionar el candidato de interés.

### **9.4. Identificar la versión que utiliza la API**

Abrir [Model registry](http://localhost:5001/#/models) en el menú izquierdo. En la fila **EMSE-2018**, localizar **Aliased versions** y pulsar la versión junto a `@candidato`. En la prueba corresponde a **Version 1**, la misma que devolvieron el formulario y Swagger.

![Registro de EMSE-2018 con el alias candidato asociado a la versión 1](imagenes/MA_mlflow_registro.png)

Desplegar **Tags**. La etiqueta `airflow_run_id` identifica la ejecución de Airflow y `configuracion` indica el candidato seleccionado, **C16** en este caso. La etiqueta `sha256` contiene la huella del archivo del modelo.

![Etiquetas de la versión 1 con el identificador de Airflow y la configuración C16](imagenes/MA_mlflow_version.png)

## **10. Almacenamiento en MinIO**

### **10.1. Iniciar sesión**

1. Abrir la [consola de MinIO](http://localhost:9001/) e ingresar el usuario `minio`.
2. Buscar `MINIO_SECRET_ACCESS_KEY` en el [archivo .env](#dónde-encontrar-las-claves) del despliegue. Copiar únicamente el valor posterior a `=`, pegarlo en **Password** y pulsar **Login**.

![Inicio de sesión en la consola de MinIO](imagenes/MA_minio_login.png)

En **Object Browser** aparecen dos espacios de almacenamiento, llamados *buckets*. **data** contiene la encuesta y los resultados del entrenamiento. **mlflow** guarda los archivos asociados al experimento.

![Vista de los buckets data y mlflow](imagenes/MA_minio_buckets.png)

### **10.2. Verificar la encuesta y los archivos del entrenamiento**

Abrir **data → emse → 2018 → raw**. Allí debe aparecer `EMSE_DatosAbiertos.csv`, de **103,1 MiB**, el archivo verificado en el paso **[3/6]** del despliegue.

![Archivo original de la EMSE en la carpeta raw](imagenes/MA_minio_raw.png)

En la barra de ruta, volver a **2018** y abrir **ejecuciones**. Seleccionar la carpeta que coincida con `airflow_run_id` y entrar en **modelo**. En las capturas, el identificador es `manual__emse_20261214T171741Z_1418`. Cada entrenamiento genera uno nuevo.

![Archivos del modelo en la carpeta de la ejecución de Airflow](imagenes/MA_minio_modelo.png)

| Archivo | Contenido |
|:---|:---|
| `ajuste.json` | Información del ajuste |
| `evaluacion.json` | Resultados de la evaluación y huella del modelo |
| `modelo_emse.joblib` | Modelo entrenado |
| `umbrales.csv` | Umbrales evaluados |

### **10.3. Localizar los archivos de MLflow**

Volver a **Object Browser** y abrir **mlflow**. El nombre de la carpeta corresponde al **Experiment ID** del apartado 9.3. En la captura es `1`. Este número identifica al experimento y puede mantenerse aunque cambie la versión del modelo.

![Carpeta del experimento 1 en el bucket mlflow](imagenes/MA_minio_mlflow.png)

Dentro de esa carpeta, seleccionar el **Run ID** de la ejecución principal y abrir **artifacts**. Comprobar que **modelo** contiene el paquete registrado y **evaluacion** contiene `evaluacion.json`, `ajuste.json` y `umbrales.csv`.

## **11. Apagado y reinicio**

### **11.1. Cerrar los servicios**

Desde la carpeta en la que se ejecutó `sh scripts/demo.sh`, cerrar los servicios y comprobar el estado del proyecto.

```bash
docker compose --profile all down &&
docker compose --profile all ps -a
```

El primer comando detiene y elimina los contenedores y las redes del proyecto. En la prueba, `down 13/13` corresponde a **11 contenedores y 2 redes**. El segundo comando muestra solo los encabezados de la tabla. Esto confirma que ya no quedan contenedores de este proyecto.

![Cierre de los servicios y tabla sin contenedores tras ejecutar docker compose ps](imagenes/MA_apagado.png)

Conservar la carpeta original, el archivo `.env` y los volúmenes de Docker. **La opción `-v` elimina los volúmenes del proyecto**, incluido el historial de PostgreSQL y los modelos de MinIO.

### **11.2. Recuperar el modelo sin volver a entrenar**

Iniciar Docker y volver a la misma carpeta, con su nombre original, el archivo `.env`, las imágenes y los volúmenes conservados. Ejecutar el bloque completo para iniciar los servicios y verificar la API sin lanzar otro entrenamiento.

```bash
docker compose --profile all up -d --no-build --wait --wait-timeout 600 \
  s3 postgres redis airflow-apiserver airflow-scheduler airflow-worker \
  airflow-dag-processor airflow-triggerer mlflow fastapi &&
docker compose --profile all exec -T fastapi python - < scripts/verificar_api.py &&
sh scripts/abrir_formulario.sh
```

Al finalizar, comprobar que la terminal muestre `HTTP 200` y `Coincidencia con MLflow`. Volver a [consultar TEST A](http://localhost:8800/formulario) y comparar la versión y el resultado con los obtenidos antes del apagado.

## **12. Solución de problemas**

| Situación | Acción |
|:---|:---|
| Docker no responde | Iniciar Docker y repetir el apartado 1.3. |
| No se encuentra el script | Repetir el apartado 3.1 y verificar los dos archivos. |
| Puerto ocupado | Revisar `docker ps`. Comprobar los puertos 5001, 5432, 8080, 8800, 9000 y 9001. |
| Falta configurar el entorno | Para una primera instalación, ejecutar `sh scripts/demo.sh` desde la carpeta raíz. |
| Airflow indica un error | Seleccionar la ejecución actual y abrir **Logs** en la primera tarea con estado `failed`. El panel general incluye errores anteriores. |
| Una tarea termina con SIGKILL | Revisar `docker stats --no-stream` y la memoria disponible para Docker. |
| Swagger devuelve 403 o 422 | Para 403, recuperar la clave y repetir [la autorización](#73-autorizar-y-ejecutar-la-consulta) sin copiar otro contenido antes de pegarla. Para 422, restaurar el ejemplo de TEST y revisar los campos. |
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

