# **Documentación técnica**

## **EMSE Argentina 2018 | MLOps I**

**Universidad de Buenos Aires | Facultad de Ingeniería**

Carrera de Especialización en Inteligencia Artificial (CEIA)

Operaciones de Aprendizaje Automático I

| | |
|---|---|
| **Alumno** | André Paolo Rojas Chacón |
| **Docente** | Facundo Adrián Lucianna |
| **Nivel de implementación** | En contenedores |
| **Año** | 2026 |

[Presentación del proyecto](../README.md) | [Manual de instalación y uso](MANUAL.md)

## **Índice**

1. [Entorno de desarrollo y despliegue](#1-entorno-de-desarrollo-y-despliegue)
2. [Optimización de recursos](#2-optimización-de-recursos)
3. [Arquitectura de los servicios](#3-arquitectura-de-los-servicios)
4. [Servicios y puertos](#4-servicios-y-puertos)
5. [Organización del repositorio](#5-organización-del-repositorio)
6. [Procesamiento y preparación de datos](#6-procesamiento-y-preparación-de-datos)
7. [Orquestación con Apache Airflow](#7-orquestación-con-apache-airflow)
8. [Entrenamiento y selección del modelo](#8-entrenamiento-y-selección-del-modelo)
9. [Seguimiento de experimentos y registro](#9-seguimiento-de-experimentos-y-registro)
10. [Almacenamiento y persistencia](#10-almacenamiento-y-persistencia)
11. [Servicio de inferencia](#11-servicio-de-inferencia)
12. [Interfaz web](#12-interfaz-web)
13. [Automatización del despliegue](#13-automatización-del-despliegue)
14. [Pruebas y validaciones](#14-pruebas-y-validaciones)
15. [Control de versiones](#15-control-de-versiones)
16. [Consideraciones de implementación](#16-consideraciones-de-implementación)

## **1. Entorno de desarrollo y despliegue**

El proyecto se desarrolló y desplegó en una **MacBook Neo 2026**, utilizando Docker Desktop para administrar los contenedores y Visual Studio Code como entorno de desarrollo.

La implementación parte de la infraestructura proporcionada por la asignatura, sobre la cual se incorporaron los componentes necesarios para procesar la encuesta EMSE, entrenar los modelos, registrar los experimentos y disponibilizar el servicio de inferencia.

### **1.1 Características del equipo**

| Característica | Especificación |
|---|---|
| Equipo | Apple MacBook Neo 2026 |
| Arquitectura | ARM64 |
| Sistema operativo | macOS |
| Memoria unificada | 8 GB |
| Memoria disponible para Docker | 3,825 GiB |
| Administración de contenedores | Docker Desktop |
| Orquestación de contenedores | Docker Compose |
| Entorno de desarrollo | Visual Studio Code |
| Control de versiones | Git y GitHub |

La memoria disponible para Docker se comprobó directamente mediante `docker info`, obteniendo un valor de 4.106.801.152 bytes.

Esta cantidad de memoria se comparte entre los servicios de almacenamiento, orquestación, entrenamiento, seguimiento de experimentos e inferencia.

### **1.2 Tecnologías y dependencias**

Las dependencias del procesamiento de datos y del modelo se instalan dentro de los contenedores, evitando depender de las bibliotecas instaladas en el sistema operativo del equipo.

| Tecnología | Versión de referencia |
|---|---|
| Python | 3.12 |
| Apache Airflow | 3.0.2 |
| MLflow Server | 3.16.1 |
| NumPy | 2.3.5 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.8.0 |
| XGBoost | 3.4.1 |
| SciPy | 1.17.0 |
| Joblib | 1.5.3 |
| Valkey | 8.1 |
| MinIO | RELEASE.2025-04-22T22-12-26Z |

Las versiones de las bibliotecas de aprendizaje automático corresponden al entorno utilizado para el entrenamiento y la recuperación del modelo.

## **2. Optimización de recursos**

Uno de los principales desafíos de la implementación fue ejecutar simultáneamente todos los servicios y completar el entrenamiento con la memoria disponible en el equipo.

Durante las primeras pruebas de integración, el consumo conjunto de los contenedores y los procesos de preparación de datos ocasionó problemas de memoria.

### **2.1 Identificación del problema**

Durante la ejecución inicial del DAG de entrenamiento, la tarea `preparar_particiones` finalizó inesperadamente.

El registro de Airflow mostró el siguiente error.

```text
CalledProcessError
emse_ml.particiones died with <Signals.SIGKILL: 9>
```

La revisión de los eventos de memoria del contenedor de entrenamiento mostró el siguiente resultado.

```text
oom 0
oom_kill 1
```

El contador `oom_kill` confirmó que un proceso perteneciente al contenedor había sido terminado por el mecanismo de protección ante falta de memoria.

El fallo se produjo durante la preparación de los datos, antes de iniciar la búsqueda de hiperparámetros.

Como consecuencia, Airflow identificó una tarea fallida y cuatro tareas dependientes que no pudieron ejecutarse.

### **2.2 Optimización de MLflow**

La revisión del consumo individual de los contenedores permitió identificar que MLflow utilizaba aproximadamente 1,46 GiB de memoria, incluso cuando no se encontraba ejecutando un entrenamiento.

A pesar de encontrarse configurado con un único worker del servidor, MLflow mantenía procesos adicionales asociados a la ejecución de trabajos.

El entrenamiento del proyecto se encuentra administrado por Apache Airflow, por lo que estos procesos adicionales resultaban innecesarios para la implementación.

Se incorporó la siguiente variable de entorno en el servicio de MLflow dentro de `docker-compose.yaml`.

```yaml
- MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
```

También se conservó la configuración del servidor con un único worker.

```yaml
--workers 1
```

La modificación permitió mantener las funcionalidades utilizadas para el seguimiento de experimentos, almacenamiento de métricas, registro de modelos y administración de versiones.

#### **Resultados obtenidos**

| Indicador | Antes de la optimización | Después de la optimización |
|---|---:|---:|
| Procesos observados en MLflow | 10 | 2 |
| Consumo de memoria | 1.493 MiB | 377,6 MiB |
| Porcentaje de memoria disponible en Docker | 38,12 % | 9,64 % |

El consumo observado del contenedor de MLflow disminuyó aproximadamente un **74,7 %**, liberando alrededor de 1,09 GiB de memoria para los demás servicios.

Las mediciones corresponden a capturas de consumo realizadas antes y después de la modificación. El consumo puede variar durante la ejecución del sistema.

### **2.3 Optimización de la lectura del dataset**

El archivo original de la EMSE contiene 56.981 registros y 309 columnas.

En la primera implementación se cargaba el archivo completo mediante Pandas y posteriormente se seleccionaban las columnas correspondientes a las preguntas originales.

Este procedimiento requería almacenar temporalmente información que no participaba en el entrenamiento.

La lectura se modificó en el archivo `depuracion.py`, utilizando el parámetro `usecols` de Pandas.

```python
df = pd.read_csv(
    ruta,
    usecols=lambda col: (
        col.startswith("q") and not col.startswith("qn")
    ),
)
```

De esta manera, la selección se realiza durante la lectura del archivo.

| Característica | Lectura original | Lectura optimizada |
|---|---:|---:|
| Registros | 56.981 | 56.981 |
| Columnas cargadas | 309 | 72 |
| Preguntas originales disponibles | 72 | 72 |
| Predictores finales | 69 | 69 |

La modificación evita la carga de 237 columnas que contienen etiquetas, indicadores derivados y variables técnicas.

Se conserva el orden de las preguntas, sus valores originales, los índices y los datos faltantes.

### **2.4 Optimización del entrenamiento**

Durante la preparación de los predictores, la codificación de las variables categóricas incrementa la cantidad de columnas de la matriz utilizada por los modelos.

La representación final contiene 449 columnas después del ajuste sobre todo el conjunto de entrenamiento.

Para reducir el consumo de memoria se aplicaron las siguientes medidas.

| Medida | Finalidad |
|---|---|
| Utilización de `float32` | Reducir el espacio ocupado por las matrices numéricas de entrenamiento. |
| Reutilización de las transformaciones | Preparar una sola vez los datos de cada partición para las configuraciones evaluadas. |
| Procesamiento secuencial de configuraciones | Evitar la ejecución simultánea de los 16 candidatos. |
| Liberación de matrices intermedias | Reducir la permanencia de estructuras temporales en memoria. |
| Almacenamiento intermedio en MinIO | Recuperar los datos correspondientes a cada etapa del entrenamiento. |
| Separación del entorno de aprendizaje automático | Mantener aisladas las dependencias de procesamiento respecto del entorno principal de Airflow. |

Por ejemplo, una matriz de 44.060 registros y 449 columnas necesita aproximadamente 150,9 MiB para almacenar sus valores en `float64`. La misma matriz en `float32` requiere aproximadamente 75,5 MiB.

Estos valores corresponden exclusivamente al almacenamiento de los elementos numéricos de la matriz.

### **2.5 Consumo de los servicios**

La siguiente tabla presenta una medición realizada después de completar el despliegue, cargar el modelo y ejecutar las pruebas de la API y del formulario web.

| Servicio | Memoria utilizada |
|---|---:|
| Airflow Worker | 526,0 MiB |
| MLflow | 375,2 MiB |
| FastAPI | 336,5 MiB |
| Airflow Scheduler | 293,3 MiB |
| Airflow DAG Processor | 254,3 MiB |
| Airflow Triggerer | 226,1 MiB |
| Airflow API Server | 214,8 MiB |
| MinIO | 172,9 MiB |
| PostgreSQL | 67,33 MiB |
| Valkey | 19,36 MiB |
| **Total aproximado** | **2.486 MiB** |

La medición corresponde al sistema en funcionamiento después de las consultas de inferencia. Durante el entrenamiento, especialmente en la búsqueda de hiperparámetros, el consumo aumenta temporalmente.

### **2.6 Validación posterior a las optimizaciones**

Después de aplicar las modificaciones se repitieron las pruebas unitarias y el entrenamiento completo.

| Verificación | Resultado |
|---|---|
| Pruebas unitarias | 49 aprobadas |
| Preparación de particiones | Correcta |
| Búsqueda de hiperparámetros | 80 ajustes completados |
| Entrenamiento y calibración | Correctos |
| Evaluación sobre TEST | Correcta |
| Registro en MLflow | Correcto |
| Inferencia mediante FastAPI | Correcta |
| Nuevos eventos `oom_kill` durante la prueba | 0 |

Las optimizaciones permitieron ejecutar el proceso completo con los recursos disponibles en la MacBook Neo 2026, conservando la configuración seleccionada y los resultados de referencia del modelo.

## **3. Arquitectura de los servicios**

La infraestructura se administra mediante Docker Compose y se encuentra organizada en servicios independientes que se comunican mediante las redes definidas en el proyecto.

![Arquitectura general](imagenes/DT_arquitectura.png)

### **3.1 Componentes de la infraestructura**

| Componente | Responsabilidad |
|---|---|
| Docker Compose | Define y administra los servicios, redes, volúmenes y dependencias. |
| Apache Airflow | Coordina las tareas del procesamiento y entrenamiento. |
| Celery | Distribuye las tareas hacia el proceso encargado de ejecutarlas. |
| Valkey | Administra la cola de mensajes utilizada por Celery. |
| MinIO | Almacena los datos y artefactos mediante una interfaz compatible con S3. |
| PostgreSQL | Conserva los metadatos de Airflow y MLflow. |
| MLflow | Administra los experimentos, métricas y versiones del modelo. |
| FastAPI | Valida las solicitudes y realiza la inferencia. |

### **3.2 Separación de responsabilidades**

La arquitectura permite mantener independientes el entrenamiento y el servicio de inferencia.

Airflow administra el procesamiento del dataset y la generación de nuevas versiones. MLflow conserva los resultados y permite identificar qué modelo se encuentra disponible. FastAPI recupera la versión correspondiente y atiende las consultas.

Esta separación permite entrenar nuevos modelos sin interrumpir las consultas realizadas sobre la versión previamente registrada.

## **4. Servicios y puertos**

Los puertos publicados permiten acceder a los servicios desde el equipo que ejecuta Docker.

Dentro de los contenedores, la comunicación se realiza utilizando los nombres de los servicios definidos en Docker Compose y sus respectivos puertos internos.

### **4.1 Puertos utilizados**

| Servicio | Puerto del equipo | Puerto interno | Finalidad |
|---|---:|---:|---|
| Airflow API Server | 8080 | 8080 | Interfaz de administración y seguimiento. |
| MLflow | 5001 | 5000 | Experimentos y registro de modelos. |
| MinIO S3 | 9000 | 9000 | Almacenamiento y recuperación de objetos. |
| MinIO Console | 9001 | 9001 | Administración visual del almacenamiento. |
| PostgreSQL | 5432 | 5432 | Acceso a las bases de datos. |
| FastAPI | 8800 | 8800 | API REST, Swagger y formulario web. |
| Valkey | Interno | 6379 | Comunicación con Celery. |

### **4.2 Direcciones de acceso local**

| Servicio | Dirección |
|---|---|
| Apache Airflow | [http://localhost:8080](http://localhost:8080) |
| MLflow | [http://localhost:5001](http://localhost:5001) |
| MinIO Console | [http://localhost:9001](http://localhost:9001) |
| FastAPI | [http://localhost:8800](http://localhost:8800) |
| Swagger UI | [http://localhost:8800/docs](http://localhost:8800/docs) |
| Formulario EMSE | [http://localhost:8800/formulario](http://localhost:8800/formulario) |

### **4.3 Comunicación interna**

Los servicios utilizan las siguientes direcciones dentro de la infraestructura de Docker.

| Servicio | Dirección interna |
|---|---|
| MLflow | `http://mlflow:5000` |
| MinIO | `http://s3:9000` |
| PostgreSQL | `postgres:5432` |
| Valkey | `redis:6379` |
| FastAPI | `http://fastapi:8800` |

La publicación de MLflow en el puerto 5001 permite utilizar un puerto diferente al 5000 del equipo anfitrión, conservando su configuración interna.

El formulario web y Swagger se encuentran integrados en FastAPI. Ambos utilizan el puerto 8800 y comparten el servicio de inferencia.

## **5. Organización del repositorio**

El código se distribuye de acuerdo con las responsabilidades de cada componente del proyecto.

### **5.1 Configuración y datos**

| Archivo o directorio | Descripción |
|---|---|
| `docker-compose.yaml` | Configuración principal de los servicios, imágenes, redes y volúmenes. |
| `.env` | Configuración local y credenciales generadas durante el despliegue. |
| `.gitignore` | Exclusión de archivos temporales, credenciales y resultados locales. |
| `datos/` | Dataset original y documentación de la fuente. |
| `datos/EMSE_DatosAbiertos.csv.gz` | Archivo comprimido de la encuesta utilizado durante el despliegue. |
| `dockerfiles/` | Configuración de las imágenes y dependencias de los servicios. |
| `pruebas/` | Pruebas unitarias del procesamiento y aprendizaje automático. |
| `docs/` | Manual de uso, documentación técnica e imágenes del proyecto. |

### **5.2 Procesamiento y entrenamiento**

El archivo `airflow/dags/emse_entrenamiento.py` contiene la definición del DAG y las dependencias entre sus tareas.

Los módulos de procesamiento se encuentran en `airflow/dags/emse_ml/`.

| Archivo | Responsabilidad |
|---|---|
| `__init__.py` | Identificación del paquete de Python. |
| `depuracion.py` | Lectura del dataset, validación de las preguntas y construcción de la variable objetivo. |
| `division.py` | Separación estratificada de los conjuntos TRAIN y TEST. |
| `particiones.py` | Generación, validación y almacenamiento de las particiones. |
| `preparacion.py` | Imputación, transformación, codificación y escalado de los predictores. |
| `modelos.py` | Definición de los clasificadores y sus configuraciones. |
| `busqueda.py` | Entrenamiento por particiones y cálculo de métricas. |
| `validacion_cruzada.py` | Ejecución y comprobación de la búsqueda de hiperparámetros. |
| `seleccion.py` | Selección del modelo, optimización del umbral, calibración y evaluación. |
| `ajuste_final.py` | Ejecución de las etapas de entrenamiento final y evaluación sobre TEST. |
| `seguimiento.py` | Registro de experimentos, parámetros y métricas en MLflow. |
| `registro.py` | Empaquetado, publicación, verificación y versionado del modelo. |

### **5.3 Servicio de inferencia**

Los archivos correspondientes al servicio de inferencia se encuentran en `dockerfiles/fastapi/`.

| Archivo | Responsabilidad |
|---|---|
| `Dockerfile` | Construcción de la imagen del servicio. |
| `requirements.txt` | Dependencias adicionales de la API. |
| `app.py` | Inicialización de FastAPI, autenticación, recuperación del modelo e inferencia. |
| `esquemas.py` | Validación de las 69 preguntas, definición de las respuestas y ejemplo de TEST. |
| `web_emse.py` | Integración del formulario web con el servicio de inferencia. |
| `formulario.html` | Interfaz gráfica, estilos y lógica de interacción con el usuario. |

### **5.4 Scripts de automatización**

| Archivo | Responsabilidad |
|---|---|
| `configurar_env.sh` | Generación de la configuración y credenciales locales. |
| `cargar_emse.sh` | Carga de la encuesta y verificación de su integridad. |
| `demo.sh` | Despliegue, entrenamiento, registro y verificación del servicio. |
| `abrir_formulario.sh` | Apertura del formulario y copia de la clave de Swagger en macOS. |
| `ejecutar_busqueda.py` | Ejecución independiente de la búsqueda de hiperparámetros. |
| `evaluar_final.py` | Evaluación independiente del modelo desarrollado en Aprendizaje de Máquina. |
| `verificar_api.py` | Comparación de las predicciones de la API con MLflow. |
| `verificar_formulario.py` | Validación de la integración entre el formulario y la API. |

## **6. Procesamiento y preparación de datos**

### **6.1 Integridad del dataset**

El archivo original contiene 56.981 registros y 309 columnas, de las cuales 72 corresponden a las preguntas originales del cuestionario.

La integridad del archivo se verifica mediante su huella SHA-256.

```text
04f146ebf70d9a28fdf36443e1772b51004e55df1881ba2bdeec2ef1bcc7c9b5
```

La verificación se realiza sobre el CSV descomprimido y se repite después de su almacenamiento en MinIO.

Esto permite comprobar que el procesamiento se realiza sobre la misma fuente de datos utilizada durante el desarrollo del modelo.

### **6.2 Depuración**

| Criterio | Procedimiento |
|---|---|
| Edad fuera del intervalo de estudio | Exclusión de los códigos 1, 2 y 8 de `q1`. |
| Edad faltante | Conservación del registro. |
| Respuesta faltante en `q24` | Exclusión del registro. |
| Codificación de `q69` | Unificación de los códigos 6 y 1. |
| Variable objetivo | Recodificación de `q24` como variable binaria. |
| Preguntas `q25` y `q26` | Exclusión de los predictores por su proximidad conceptual y temporal con la variable objetivo. |

### **6.3 Resultado de la depuración**

| Etapa | Registros disponibles |
|---|---:|
| Dataset original | 56.981 |
| Aplicación del criterio de edad | 56.405 |
| Exclusión de registros sin variable objetivo | 55.076 |

La variable objetivo se representa mediante el valor 1 para las respuestas afirmativas y 0 para las negativas.

### **6.4 División del dataset**

La división se realiza mediante un procedimiento estratificado, utilizando una semilla de 42 y reservando el 20 % de los registros para la evaluación final.

| Conjunto | Registros | Positivos | Negativos |
|---|---:|---:|---:|
| TRAIN | 44.060 | 9.480 | 34.580 |
| TEST | 11.016 | 2.370 | 8.646 |

Se comprueba la correspondencia entre los índices de los predictores y la variable objetivo, así como la ausencia de registros compartidos entre ambas particiones.

### **6.5 Transformación de los predictores**

| Variable | Tratamiento |
|---|---|
| Estatura (`q4`) | Imputación mediante la mediana y generación de cuatro intervalos adicionales. |
| Peso (`q5`) | Imputación mediante la mediana y transformación logarítmica con `log1p`. |
| Variables categóricas | Conservación de las omisiones como categoría y codificación mediante OneHotEncoder. |
| Variables numéricas | Estandarización mediante StandardScaler. |

Las transformaciones se ajustan exclusivamente sobre los datos de entrenamiento correspondientes a cada partición.

Al realizar el ajuste final sobre TRAIN, las 69 variables originales generan una representación de 449 columnas.

El servicio de inferencia conserva estas transformaciones para procesar las nuevas consultas bajo las mismas condiciones utilizadas durante el entrenamiento.

## **7. Orquestación con Apache Airflow**

El procesamiento se administra mediante el DAG `emse_entrenamiento`.

![Flujo de entrenamiento](imagenes/DT_entrenamiento.png)

### **7.1 Tareas del DAG**

| Tarea | Operación |
|---|---|
| `validar_fuente` | Recupera el CSV de MinIO y comprueba su tamaño e integridad. |
| `preparar_particiones` | Depura los registros, genera TRAIN y TEST y almacena las particiones. |
| `buscar_modelos` | Ejecuta la validación cruzada y genera las métricas de las configuraciones evaluadas. |
| `entrenar_y_calibrar` | Selecciona la configuración, optimiza el umbral y entrena el modelo definitivo. |
| `evaluar_modelo` | Recupera el modelo entrenado y realiza la evaluación sobre TEST. |
| `registrar_modelo` | Registra los experimentos, publica el modelo y actualiza el alias en MLflow. |

### **7.2 Ejecución de las tareas**

El DAG se ejecuta bajo demanda y mantiene una dependencia secuencial entre las tareas.

Cada ejecución dispone de un identificador propio que permite relacionar sus resultados con los archivos almacenados en MinIO y las versiones registradas en MLflow.

Los datos intermedios se conservan en MinIO. Airflow intercambia entre las tareas las referencias y los metadatos necesarios para recuperarlos.

El procesamiento de aprendizaje automático se ejecuta mediante un entorno de Python independiente dentro del worker.

```text
/opt/emse/bin/python
```

Esta separación permite utilizar las dependencias requeridas por el modelo sin interferir con las utilizadas por Airflow.

## **8. Entrenamiento y selección del modelo**

### **8.1 Búsqueda de hiperparámetros**

Se evaluaron 16 configuraciones correspondientes a cuatro familias de clasificadores.

| Modelo | Configuraciones | Ajustes |
|---|---:|---:|
| Regresión logística | 6 | 30 |
| Árbol de decisión | 4 | 20 |
| Random Forest | 2 | 10 |
| XGBoost | 4 | 20 |
| **Total** | **16** | **80** |

La búsqueda utiliza validación cruzada estratificada de cinco particiones.

Para cada configuración se conservan las predicciones obtenidas fuera de la partición de entrenamiento, conocidas como predicciones OOF (*Out of Fold*).

Estas predicciones permiten evaluar los umbrales manteniendo TEST reservado para la evaluación final.

### **8.2 Selección del umbral**

El criterio principal de selección es el F1 medio de las cinco particiones.

Inicialmente se utiliza un umbral común de 0,50. Bajo esta condición, la configuración C12 de Random Forest obtiene el mayor F1 medio.

Posteriormente se evalúan 91 umbrales entre 0,05 y 0,95 para las mejores configuraciones de regresión logística, Random Forest y XGBoost.

![Comparación de los umbrales](imagenes/DT_comparacion.png)

Al optimizar el umbral, XGBoost alcanza el mejor resultado de validación.

### **8.3 Configuración seleccionada**

| Parámetro | Valor |
|---|---|
| Identificador | C16 |
| Modelo | XGBoost |
| Número de árboles | 200 |
| Profundidad máxima | 3 |
| Tasa de aprendizaje | 0,1 |
| Proporción de registros por árbol | 0,8 |
| Proporción de columnas por árbol | 0,8 |
| Tratamiento del desbalance | Ponderación de clases |
| Umbral original | 0,57 |
| F1 medio de validación | 0,5877 |

### **8.4 Calibración**

Los puntajes del modelo ponderado se calibran mediante una función logística ajustada sobre las predicciones OOF de TRAIN.

La transformación se aplica tanto a los puntajes como al umbral original.

| Escala | Umbral |
|---|---:|
| Puntaje original | 0,570000 |
| Probabilidad calibrada | 0,276963 |

Se verifica que ambas escalas produzcan las mismas decisiones de clasificación.

La calibración permitió mejorar la calidad de las probabilidades obtenidas.

| Métrica | Sin calibración | Con calibración |
|---|---:|---:|
| Brier Score | 0,1620 | 0,1218 |
| Log Loss | 0,4946 | 0,3865 |

### **8.5 Evaluación final**

El modelo se evalúa sobre TEST después de definir su configuración y su umbral.

| Métrica | Resultado |
|---|---:|
| Accuracy | 0,7967 |
| Balanced Accuracy | 0,7461 |
| Precision | 0,5218 |
| Recall | 0,6574 |
| F1 | 0,5818 |
| ROC-AUC | 0,8329 |

Los resultados corresponden a la partición de prueba de la EMSE Argentina 2018 y reproducen los valores obtenidos durante el trabajo de Aprendizaje de Máquina.

## **9. Seguimiento de experimentos y registro**

### **9.1 Organización de experimentos**

MLflow administra el experimento `EMSE-2018`.

Cada entrenamiento genera una ejecución principal y 16 ejecuciones asociadas, correspondientes a las configuraciones evaluadas.

La ejecución principal reúne los resultados de la búsqueda, la configuración seleccionada, los umbrales y las métricas de evaluación final.

Las ejecuciones asociadas permiten consultar y comparar los hiperparámetros y resultados de cada candidato.

### **9.2 Registro del modelo**

El modelo seleccionado se empaqueta utilizando el formato PyFunc de MLflow.

El paquete incluye los componentes necesarios para reproducir la inferencia.

- Preparación de los predictores.
- Clasificador entrenado.
- Calibrador de probabilidades.
- Umbral de clasificación.
- Código y dependencias requeridas para recuperar el modelo.

Antes de publicar una versión se verifica la integridad del archivo mediante SHA-256 y se comprueba su recuperación desde el almacenamiento de artefactos.

### **9.3 Administración de versiones**

| Propiedad | Valor |
|---|---|
| Nombre del experimento | `EMSE-2018` |
| Nombre del modelo registrado | `EMSE-2018` |
| Alias utilizado | `candidato` |
| Estado requerido | `READY` |

Durante las pruebas de integración se registraron tres versiones del modelo.

![Registro de modelos en MLflow](imagenes/DT_registro.webp)

Cada versión mantiene información sobre la ejecución de Airflow, la configuración seleccionada y la huella del archivo correspondiente.

### **9.4 Actualización automática**

![Actualización del modelo de inferencia](imagenes/DT_versiones.png)

FastAPI consulta el alias `candidato` antes de realizar una inferencia.

Si la versión disponible coincide con la que se encuentra cargada en memoria, se reutiliza el modelo existente.

Cuando cambia la versión, se recuperan el modelo y el umbral correspondientes a la nueva ejecución.

Este procedimiento permite actualizar el servicio de inferencia sin reconstruir su imagen ni reiniciar el contenedor.

## **10. Almacenamiento y persistencia**

### **10.1 MinIO**

Se utilizan dos espacios de almacenamiento o buckets.

| Bucket | Contenido |
|---|---|
| `data` | Dataset original, particiones y resultados del procesamiento. |
| `mlflow` | Artefactos asociados a los experimentos y modelos registrados. |

El dataset original se almacena en la siguiente ubicación.

```text
s3://data/emse/2018/raw/EMSE_DatosAbiertos.csv
```

Cada entrenamiento dispone de una ruta independiente.

```text
s3://data/emse/2018/ejecuciones/<airflow_run_id>/
```

### **10.2 Archivos generados por entrenamiento**

| Archivo | Contenido |
|---|---|
| `train.csv.gz` | Conjunto de entrenamiento. |
| `test.csv.gz` | Conjunto reservado para evaluación. |
| `particiones.json` | Resumen de las particiones. |
| `busqueda/metricas_pliegues.csv` | Métricas de cada ajuste. |
| `busqueda/resumen.csv` | Resultados agregados por configuración. |
| `busqueda/puntajes_oof.csv` | Predicciones fuera de partición. |
| `busqueda/busqueda.json` | Información de control de la búsqueda. |
| `modelo/modelo_emse.joblib` | Modelo entrenado y sus transformaciones. |
| `modelo/ajuste.json` | Información del ajuste final. |
| `modelo/umbrales.csv` | Resultados de la evaluación de umbrales. |
| `modelo/evaluacion.json` | Métricas finales e información de integridad. |

### **10.3 PostgreSQL**

PostgreSQL mantiene dos bases de datos independientes.

| Base de datos | Información almacenada |
|---|---|
| `airflow` | Ejecuciones del DAG, estados de tareas y metadatos de orquestación. |
| `mlflow_db` | Experimentos, parámetros, métricas, modelos registrados y versiones. |

Los archivos del dataset y del modelo se conservan en MinIO, mientras que PostgreSQL mantiene los metadatos que permiten identificarlos y recuperarlos.

### **10.4 Volúmenes persistentes**

Docker Compose utiliza volúmenes para conservar los datos después de detener o recrear los contenedores.

| Volumen | Servicio |
|---|---|
| `db_data` | PostgreSQL |
| `minio_data` | MinIO |

Durante las pruebas se comprobó que el historial de ejecuciones, los experimentos y las versiones del modelo permanecieron disponibles después de detener y volver a iniciar la infraestructura conservando los volúmenes.

## **11. Servicio de inferencia**

FastAPI proporciona el servicio REST encargado de recibir las respuestas, validar su contenido, recuperar el modelo y devolver la clasificación.

### **11.1 Endpoints principales**

| Método | Ruta | Función |
|---|---|---|
| GET | `/` | Consulta del estado y versión del servicio. |
| GET | `/docs` | Documentación interactiva mediante Swagger UI. |
| GET | `/openapi.json` | Especificación OpenAPI. |
| POST | `/predict/` | Clasificación de una encuesta. |

### **11.2 Validación de entrada**

La API utiliza Pydantic para comprobar la estructura y los valores recibidos.

La solicitud debe contener un objeto `features` con las 69 preguntas utilizadas durante el entrenamiento.

| Característica | Validación |
|---|---|
| Cantidad de preguntas | 69 |
| Edad | Códigos del 3 al 7 o valor ausente |
| Estatura | Metros |
| Peso | Kilogramos |
| Variables categóricas | Códigos correspondientes al cuestionario |
| Respuestas omitidas | `null` |
| Campos adicionales | Rechazados |
| Variable objetivo | Excluida |

Las preguntas `q24`, `q25` y `q26` se encuentran excluidas de las entradas aceptadas por el modelo.

### **11.3 Autenticación**

El endpoint `POST /predict/` requiere una clave de acceso mediante el encabezado HTTP `api-key`.

La clave se genera durante la configuración inicial del proyecto y se almacena en la variable `EMSE_API_KEY` del archivo `.env`.

Cada instalación genera sus propias credenciales.

### **11.4 Formato de respuesta**

El siguiente resultado corresponde a una encuesta real del conjunto TEST procesada durante las pruebas de integración.

```json
{
  "clase": "No",
  "probabilidad": 0.04234926287492643,
  "umbral_probabilidad": 0.276962755574143,
  "version_modelo": 3,
  "aviso": "Clasifica la respuesta declarada a q24. Sin valor diagnóstico ni predictivo de intentos futuros."
}
```

### **11.5 Códigos de respuesta HTTP**

| Código | Interpretación |
|---|---|
| 200 | Solicitud procesada correctamente. |
| 403 | Clave de acceso ausente o incorrecta. |
| 422 | Error de validación de los datos recibidos. |
| 503 | Modelo no disponible o inconsistencia durante su recuperación. |

## **12. Interfaz web**

El formulario se desarrolló utilizando HTML, CSS y JavaScript y se encuentra integrado dentro del servicio FastAPI.

Esta implementación permite incorporar una interfaz gráfica sin utilizar un servidor web adicional, construir otra imagen de Docker o publicar un nuevo puerto.

### **12.1 Modalidades de consulta**

| Modalidad | Funcionamiento |
|---|---|
| Encuestas reales | Recuperación y clasificación de dos registros fijos del conjunto TEST. |
| Ingreso de respuestas | Clasificación de una encuesta completada o modificada desde el formulario. |

### **12.2 Rutas del formulario**

| Método | Ruta | Función |
|---|---|---|
| GET | `/formulario` | Entrega de la interfaz web. |
| POST | `/formulario/test/A` | Clasificación de la encuesta A. |
| POST | `/formulario/test/B` | Clasificación de la encuesta B. |
| POST | `/formulario/clasificar` | Clasificación de respuestas personalizadas. |

El procesamiento de las solicitudes se realiza mediante las mismas funciones de inferencia utilizadas por la API REST.

La clave de acceso se administra dentro del servidor y permanece fuera del código HTML entregado al navegador.

Las rutas del formulario permiten realizar consultas sin proporcionar credenciales desde el cliente. Por lo tanto, cualquier usuario con acceso a estas rutas puede utilizar el servicio de clasificación.

### **12.3 Encuestas de referencia**

| Característica | Encuesta A | Encuesta B |
|---|---:|---:|
| Índice original | 37706 | 44832 |
| Respuesta declarada | No | Sí |
| Probabilidad estimada | 4,23 % | 67,67 % |
| Clasificación | No | Sí |

Ambos registros pertenecen al conjunto TEST y permiten comprobar el comportamiento del servicio con resultados de ambas clases.

## **13. Automatización del despliegue**

El archivo `scripts/demo.sh` concentra las operaciones necesarias para desplegar la infraestructura y verificar su funcionamiento.

### **13.1 Etapas de automatización**

| Etapa | Operación |
|---|---|
| 1. Configuración | Verificación de Docker y generación de las credenciales locales. |
| 2. Construcción | Construcción de las imágenes necesarias para el proyecto. |
| 3. Almacenamiento | Inicio de MinIO, comprobación de los buckets, carga y validación del dataset. |
| 4. Servicios | Inicio de PostgreSQL, Valkey, Airflow, MLflow y FastAPI. |
| 5. Entrenamiento | Activación, ejecución y seguimiento del DAG. |
| 6. Verificación | Comprobación del modelo registrado y validación de las predicciones. |

El script comprueba el estado de los servicios antes de continuar con las operaciones que dependen de ellos.

También verifica que el modelo identificado mediante el alias `candidato` corresponda a la ejecución de Airflow iniciada durante el despliegue.

### **13.2 Configuración de credenciales**

Las credenciales se generan mediante `scripts/configurar_env.sh`.

| Variable | Finalidad |
|---|---|
| `PG_PASSWORD` | Autenticación de PostgreSQL. |
| `MINIO_SECRET_ACCESS_KEY` | Acceso al almacenamiento de MinIO. |
| `AIRFLOW_SECRET_KEY` | Configuración de seguridad de Airflow. |
| `AIRFLOW_API_JWT_SECRET` | Configuración de autenticación interna de Airflow. |
| `AIRFLOW_FERNET_KEY` | Cifrado de información administrada por Airflow. |
| `_AIRFLOW_WWW_USER_PASSWORD` | Acceso a la interfaz de Airflow. |
| `EMSE_API_KEY` | Autenticación del servicio de inferencia. |

El archivo `.env` se conserva en el equipo donde se realiza la instalación y se encuentra excluido del control de versiones.

## **14. Pruebas y validaciones**

### **14.1 Pruebas unitarias**

Las pruebas unitarias se encuentran en el directorio `pruebas/`.

Durante el desarrollo se verificaron las operaciones de depuración, división, preparación, construcción de modelos, búsqueda de hiperparámetros, selección del umbral y evaluación.

El resultado obtenido fue el siguiente.

```text
Ran 49 tests in 2.784s

OK
```

Las pruebas pueden ejecutarse utilizando la imagen del worker de Airflow.

```bash
docker run --rm \
  -v "$PWD:/proyecto:ro" \
  -w /proyecto \
  -e PYTHONPATH=/proyecto/airflow/dags \
  --entrypoint /opt/emse/bin/python \
  emse-airflow-worker:0.2.0 \
  -B -m unittest discover \
  -s pruebas \
  -p "test_*.py"
```

### **14.2 Pruebas de integración**

| Componente | Verificación | Resultado |
|---|---|---|
| Airflow | Ejecución de las seis tareas del DAG. | Correcto |
| MinIO | Almacenamiento y recuperación de datos y artefactos. | Correcto |
| PostgreSQL | Persistencia de ejecuciones y versiones. | Correcto |
| Valkey | Comunicación mediante la cola de mensajes. | Correcto |
| MLflow | Registro de experimentos y modelos. | Correcto |
| FastAPI | Inferencia con encuestas reales de TEST. | Correcto |
| Swagger | Autenticación y ejecución de solicitudes. | Correcto |
| Formulario web | Clasificación de encuestas reales y personalizadas. | Correcto |

### **14.3 Verificación de la API y del formulario**

El script `verificar_api.py` compara las respuestas del servicio con las obtenidas directamente mediante el modelo registrado en MLflow.

Se utilizan dos encuestas reales del conjunto TEST, una completa y otra con valores faltantes.

```bash
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_api.py
```

El script `verificar_formulario.py` comprueba la disponibilidad de la interfaz, la correspondencia entre las diferentes modalidades de consulta y el rechazo de solicitudes inválidas.

```bash
docker compose --profile all exec -T fastapi \
  python - < scripts/verificar_formulario.py
```

### **14.4 Ejecución de referencia**

La siguiente ejecución corresponde a una prueba completa de integración realizada en la MacBook Neo 2026.

![Ejecución completa del DAG](imagenes/airflow.webp)

| Indicador | Resultado |
|---|---|
| DAG | `emse_entrenamiento` |
| Fecha | 13 de diciembre de 2026 |
| Identificador | `manual__emse_20261213T200558Z_90690` |
| Tareas completadas | 6 de 6 |
| Duración | 2 minutos y 24 segundos |
| Modelo seleccionado | XGBoost C16 |
| Versión registrada | 3 |
| Estado | `success` |

La duración corresponde exclusivamente a la ejecución del DAG, después de iniciar los servicios.

### **14.5 Persistencia y recuperación**

Se realizó una prueba adicional deteniendo y eliminando los contenedores mediante Docker Compose, conservando los volúmenes de PostgreSQL y MinIO.

Después de iniciar nuevamente los servicios se verificaron los siguientes resultados.

- Recuperación de las tres versiones registradas en MLflow.
- Conservación de los experimentos anteriores.
- Recuperación del modelo mediante el alias `candidato`.
- Carga de la versión 3 durante la primera consulta válida.
- Coincidencia de las predicciones con las obtenidas antes del reinicio.

El tiempo observado para recuperar los servicios con las imágenes existentes fue de aproximadamente 127 segundos.

## **15. Control de versiones**

El desarrollo se realizó de manera incremental mediante Git, conservando etiquetas asociadas a los principales avances del proyecto.

| Versión | Funcionalidad incorporada |
|---|---|
| `v0.1.0` | Reproducción del modelo desarrollado en Aprendizaje de Máquina. |
| `v0.2.0` | Pipeline de entrenamiento integrado con Airflow y MinIO. |
| `v0.4.0` | Integración de Airflow, MinIO, MLflow y FastAPI. |
| `v0.5.0` | Automatización del despliegue y verificación del servicio de inferencia. |
| `v0.6.0` | Incorporación de la interfaz web y sus pruebas de integración. |

El proyecto utiliza tres mecanismos de versionado con responsabilidades diferentes.

| Elemento | Administración |
|---|---|
| Código fuente e infraestructura | Git y GitHub |
| Modelo de aprendizaje automático | MLflow Model Registry |
| Versión del servicio REST | FastAPI y OpenAPI |

Por este motivo, la versión del repositorio, la versión de la API y la versión del modelo pueden presentar valores diferentes.

## **16. Consideraciones de implementación**

La arquitectura permite ejecutar el ciclo completo de aprendizaje automático en un entorno local de recursos limitados.

La utilización de contenedores facilita la reproducción de las dependencias. La separación entre entrenamiento e inferencia permite incorporar nuevas versiones del modelo sin reconstruir el servicio de consulta.

La configuración implementada está orientada a un entorno académico y de evaluación. Para su utilización en una infraestructura pública se requiere considerar adicionalmente el control de acceso a los servicios, el cifrado de las comunicaciones, la administración de credenciales, las políticas de respaldo y la supervisión de los recursos.

La incorporación de futuras ediciones de la encuesta requerirá revisar la correspondencia entre los cuestionarios, las distribuciones de las variables y los criterios de validación utilizados durante el procesamiento.

---

[Volver al README principal](../README.md) | [Consultar el manual de instalación y uso](MANUAL.md)
