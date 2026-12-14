<p align="center">
  <img src="docs/imagenes/emse.webp" width="150" alt="EMSE Argentina 2018">
</p>

# **Clasificación de la ideación suicida declarada en estudiantes de la EMSE Argentina 2018**

**Universidad de Buenos Aires | Facultad de Ingeniería**

Carrera de Especialización en Inteligencia Artificial (CEIA)

**Operaciones de Aprendizaje Automático I | Trabajo Práctico Final**

| | |
|---|---|
| **Alumno** | André Paolo Rojas Chacón |
| **Docente** | Dr. Ing. Facundo Adrián Lucianna |
| **Nivel de implementación** | En contenedores |
| **Año** | 2026 |

## **Documentación del proyecto**

| Documento | Contenido |
|---|---|
| **[Manual de instalación y uso](docs/MANUAL.md)** | Requisitos, instalación desde cero, despliegue automatizado, acceso a los servicios y consultas al modelo. |
| **[Documentación técnica](docs/DOCUMENTACION_TECNICA.md)** | Estructura del repositorio, descripción de los archivos, metodología, funcionamiento de los componentes y pruebas. |

> Para ejecutar el proyecto por primera vez, consultar el **[Manual de instalación y uso](docs/MANUAL.md)**. El despliegue completo se encuentra automatizado mediante un único comando.

## **1. Introducción**

La salud de los adolescentes está relacionada con sus hábitos, sus experiencias y las condiciones del entorno en el que viven. La alimentación, la actividad física, el consumo de sustancias, la convivencia escolar y los vínculos familiares forman parte de las dimensiones que permiten estudiarla.

La **Encuesta Mundial de Salud Escolar (EMSE)** reúne información sobre estos aspectos a partir de las respuestas de los propios estudiantes.

Su tercera edición en Argentina se realizó entre mayo y diciembre de 2018 y contó con la participación de **57.095 estudiantes de 523 escuelas**, principalmente de 13 a 17 años. De los cuestionarios completados, 56.981 conforman la base de datos utilizada en este trabajo.

Entre las preguntas relacionadas con la salud mental se encuentra la pregunta 29 del cuestionario argentino, identificada como `q24` en el dataset.

> Durante los últimos 12 meses, ¿alguna vez consideraste seriamente la posibilidad de intentar suicidarte?

Esta pregunta constituye la variable objetivo del problema de clasificación.

### **1.1 Antecedentes**

En el curso de **Aprendizaje de Máquina** se desarrolló un modelo de clasificación supervisada para estudiar qué información aportan las demás respuestas de la encuesta al momento de distinguir entre quienes declararon haber tenido dicha consideración y quienes declararon no haberla tenido.

El trabajo comprendió el análisis exploratorio, la depuración de los datos, la preparación de los predictores, la comparación de modelos y la evaluación de distintas alternativas de optimización.

Como resultado, se seleccionó un modelo **XGBoost con ponderación de clases**, utilizando 69 preguntas del cuestionario como variables predictoras.

### **1.2 Justificación del proyecto**

La salud mental de los adolescentes constituye una problemática de especial relevancia para la sociedad. La diversidad de experiencias personales, familiares y escolares que intervienen en esta etapa de la vida hace necesario estudiar el problema desde distintas perspectivas.

En particular, la ideación suicida plantea una dificultad importante para su estudio. Comprender qué características y experiencias se encuentran relacionadas con ella requiere analizar una cantidad considerable de información y considerar las relaciones que pueden existir entre distintas variables.

La elección de la **Encuesta Mundial de Salud Escolar Argentina 2018** responde precisamente a esta necesidad. Su cobertura, la cantidad de registros disponibles y la diversidad de preguntas permiten estudiar, dentro de una misma población, aspectos relacionados con la salud mental, la alimentación, la actividad física, el consumo de sustancias, la intimidación escolar y las relaciones familiares.

El análisis exploratorio realizado en Aprendizaje de Máquina permitió observar, por ejemplo, que entre los estudiantes que declararon no haberse sentido solos durante los últimos doce meses, el 7,33 % manifestó haber considerado seriamente intentar suicidarse. Entre quienes declararon haberse sentido solos siempre, esta proporción alcanzó el 67,65 %.

Estas diferencias motivan el estudio conjunto de las respuestas. Las herramientas de inteligencia artificial permiten explorar patrones, evaluar la información que aporta cada variable y estudiar relaciones que pueden resultar difíciles de reconocer mediante el análisis individual de las preguntas.

Desde esta perspectiva, el proyecto busca contribuir al estudio de una problemática de interés social mediante la aplicación de herramientas de aprendizaje automático sobre datos reales y de acceso público.

La incorporación de **MLOps** permite, además, extender el alcance del trabajo desarrollado originalmente en el entorno de experimentación. La automatización del entrenamiento, la trazabilidad de los resultados y la disponibilidad del modelo mediante una API REST facilitan su reproducción, evaluación e integración con otras aplicaciones.

Esta infraestructura ofrece una base para futuras investigaciones, la incorporación de nuevas ediciones de la encuesta y la comparación de modelos bajo condiciones reproducibles, previa revisión de la compatibilidad de los datos y validación de los resultados.

### **1.3 Objetivo del proyecto**

Implementar el modelo desarrollado en Aprendizaje de Máquina en un entorno de servicios basado en contenedores, automatizando la preparación de los datos, el entrenamiento, la evaluación, el registro y la disponibilidad del modelo mediante una API REST.

La implementación permite reproducir el proceso completo, comparar experimentos, conservar las versiones obtenidas y consultar el modelo desde otras aplicaciones o mediante una interfaz web.

**El alcance del modelo se limita a la clasificación de la respuesta declarada en la encuesta. El resultado carece de valor diagnóstico y predictivo de intentos futuros.**

## **2. Descripción del servicio**

El sistema recibe las respuestas correspondientes a las 69 preguntas utilizadas por el modelo y devuelve la clasificación estimada de `q24`.

Cada consulta proporciona cuatro resultados principales.

| Resultado | Descripción |
|---|---|
| **Clase** | Respuesta estimada, Sí o No. |
| **Probabilidad** | Probabilidad calibrada de una respuesta afirmativa. |
| **Umbral** | Valor utilizado para determinar la clase. |
| **Versión del modelo** | Identificador de la versión registrada en MLflow que realizó la clasificación. |

Se dispone de dos modalidades de consulta.

- **API REST.** Permite integrar el modelo con otras aplicaciones mediante solicitudes HTTP en formato JSON. Incluye autenticación mediante API Key y documentación interactiva con Swagger.
- **Formulario web.** Permite consultar dos encuestas reales del conjunto de prueba o ingresar respuestas personalizadas mediante una interfaz gráfica. La autorización se gestiona desde el servidor.

Ambas modalidades utilizan el mismo modelo y el mismo procedimiento de inferencia.

## **3. Arquitectura del proyecto**

La implementación toma como referencia la infraestructura proporcionada por la asignatura y utiliza Docker Compose para administrar los servicios, sus dependencias, las redes de comunicación y la persistencia de los datos.

![Arquitectura general del proyecto](docs/imagenes/arquitectura.png)

### **3.1 Tecnologías utilizadas**

| Tecnología | Función dentro del proyecto |
|---|---|
| **Docker y Docker Compose** | Construcción, configuración y ejecución de los servicios en contenedores. |
| **Apache Airflow** | Orquestación del procesamiento de datos y del entrenamiento del modelo. |
| **MLflow** | Seguimiento de experimentos, registro de métricas, administración y versionado de modelos. |
| **MinIO** | Almacenamiento del dataset, las particiones y los artefactos mediante una interfaz compatible con Amazon S3. |
| **PostgreSQL** | Almacenamiento de los metadatos de Airflow y MLflow. |
| **Celery y Valkey** | Distribución y ejecución de las tareas de Airflow mediante una cola de mensajes. |
| **FastAPI** | Implementación de la API REST y servicio del formulario web. |
| **Pandas y NumPy** | Procesamiento y transformación de los datos. |
| **Scikit-learn y XGBoost** | Entrenamiento, validación, calibración y evaluación de los modelos. |
| **HTML, CSS y JavaScript** | Implementación de la interfaz web de consulta. |

## **4. Procesamiento de datos y entrenamiento**

El dataset original contiene 56.981 registros y 309 columnas, de las cuales 72 corresponden a las preguntas originales del cuestionario.

Durante la depuración se excluyen los registros con edades informadas fuera del intervalo de estudio y aquellos que carecen de respuesta en la variable objetivo.

También se excluyen de los predictores las preguntas `q25` y `q26`, relacionadas con la planificación y los intentos de suicidio durante el mismo período estudiado.

El conjunto resultante conserva **55.076 registros y 69 variables predictoras**.

| Conjunto | Registros | Respuestas afirmativas | Respuestas negativas |
|---|---:|---:|---:|
| Entrenamiento (TRAIN) | 44.060 | 9.480 | 34.580 |
| Prueba (TEST) | 11.016 | 2.370 | 8.646 |
| **Total** | **55.076** | **11.850** | **43.226** |

### **4.1 Orquestación con Apache Airflow**

El procesamiento se organiza mediante el DAG `emse_entrenamiento`, compuesto por seis tareas que comprenden desde la validación del archivo original hasta el registro del modelo evaluado.

![Pipeline de entrenamiento en Apache Airflow](docs/imagenes/entrenamiento.png)

La búsqueda de hiperparámetros comprende cuatro familias de modelos.

| Modelo | Configuraciones evaluadas |
|---|---:|
| Regresión logística | 6 |
| Árbol de decisión | 4 |
| Random Forest | 2 |
| XGBoost | 4 |
| **Total** | **16** |

Cada configuración se evalúa mediante validación cruzada estratificada de cinco particiones, completando 80 ajustes durante la búsqueda.

La selección del modelo, sus hiperparámetros y el umbral de clasificación se realiza exclusivamente con TRAIN. El conjunto TEST se reserva para la evaluación final.

### **4.2 Registro y ciclo de vida del modelo**

MLflow permite consultar los experimentos realizados, comparar las configuraciones y conservar las métricas y los artefactos asociados a cada entrenamiento.

El modelo seleccionado se registra bajo el nombre `EMSE-2018`, utilizando el alias `candidato` para identificar la versión disponible para inferencia.

![Actualización automática del modelo](docs/imagenes/versiones.png)

Cuando se registra una nueva versión y se actualiza el alias, FastAPI recupera el modelo correspondiente en la siguiente consulta válida, sin necesidad de reconstruir el contenedor.

De esta manera, el entrenamiento y la inferencia pueden realizarse de forma independiente, conservando la trazabilidad de las versiones anteriores.

## **5. Resultados obtenidos**

La configuración seleccionada corresponde a **XGBoost con ponderación de clases y profundidad máxima de 3**.

Para interpretar su desempeño se utilizaron dos referencias. La primera asigna una respuesta negativa a todos los registros. La segunda utiliza la frecuencia de soledad declarada en la pregunta `q22`.

### **5.1 Evaluación sobre el conjunto de prueba**

| Modelo | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Siempre No | 0,7849 | 0,0000 | 0,0000 | 0,0000 |
| Heurística basada en `q22` | 0,8046 | 0,5582 | 0,4392 | 0,4916 |
| **XGBoost** | **0,7967** | **0,5218** | **0,6574** | **0,5818** |

![Matriz de confusión del modelo seleccionado](docs/imagenes/matriz.png)

De las 2.370 respuestas afirmativas presentes en TEST, el modelo identificó correctamente 1.558, frente a las 1.041 identificadas por la heurística.

La incorporación de las demás preguntas permitió identificar 517 respuestas afirmativas adicionales, aunque también produjo 604 falsos positivos más.

El modelo obtuvo un ROC-AUC de 0,8329 y una exactitud balanceada de 0,7461. La calibración de las probabilidades permitió conservar las decisiones de clasificación utilizando un umbral equivalente al 27,70 %.

## **6. Automatización y verificación del servicio**

El proyecto incorpora un procedimiento de despliegue automatizado que permite ejecutar el ciclo completo desde una instalación nueva.

El script `demo.sh` realiza la configuración del entorno, la construcción de las imágenes, la carga y verificación de los datos, el inicio de los servicios, la ejecución del entrenamiento y la comprobación de las predicciones.

Durante el desarrollo se verificaron los siguientes aspectos.

- Ejecución satisfactoria de 49 pruebas unitarias.
- Ejecución completa de las seis tareas de Airflow.
- Registro y recuperación de versiones del modelo en MLflow.
- Persistencia de los datos después de recrear los contenedores.
- Coincidencia de las predicciones obtenidas mediante MLflow, la API REST y el formulario web.
- Validación de credenciales y rechazo de entradas incorrectas en la API.

## **7. Entorno de implementación y optimización de recursos**

El desarrollo, despliegue y las pruebas de integración del proyecto se realizaron en una **MacBook Neo 2026, con 8 GB de memoria unificada**, utilizando macOS y Docker Desktop, con aproximadamente 4 GB de memoria disponibles para la ejecución de los contenedores.

Una de las dificultades durante la implementación fue conseguir que todos los servicios pudieran ejecutarse simultáneamente con los recursos disponibles, especialmente durante las etapas de preparación de datos y entrenamiento.

Para ello, se optimizó la configuración de MLflow, la lectura del dataset y el procesamiento de las matrices de entrenamiento. Estas medidas permitieron completar el ciclo de entrenamiento, evaluación, registro e inferencia, conservando las características del modelo desarrollado en Aprendizaje de Máquina.

En las mediciones realizadas, el consumo de memoria del contenedor de MLflow se redujo aproximadamente un 75 %. Los procedimientos aplicados y los resultados obtenidos se describen en la [documentación técnica](docs/DOCUMENTACION_TECNICA.md).

## **8. Fuentes y referencias**

- [Encuesta Mundial de Salud Escolar Argentina 2018](https://datos.salud.gob.ar/dataset/76d53a00-a42f-45c7-81be-197b6c357937), Ministerio de Salud de la Nación Argentina.
- [Resumen ejecutivo de la tercera Encuesta Mundial de Salud Escolar](https://www.argentina.gob.ar/sites/default/files/bancos/2020-01/encuesta-mundial-salud-escolar-2018.pdf).
- [Repositorio base de la asignatura](https://github.com/facundolucianna/amq2-service-ml), Facundo Adrián Lucianna.
- [Implementación de referencia proporcionada por el docente](https://github.com/facundolucianna/amq2-service-ml/tree/example_implementation).
- Rojas Chacón, André Paolo. *Clasificación de la ideación suicida declarada en estudiantes de la EMSE Argentina 2018*. Trabajo Práctico Final de Aprendizaje de Máquina, CEIA, FIUBA, 2026.

### **Licencia de los datos**

Los datos utilizados pertenecen a la base pública de la Encuesta Mundial de Salud Escolar Argentina 2018 y se encuentran disponibles bajo la licencia [Creative Commons Atribución 4.0 Internacional](https://creativecommons.org/licenses/by/4.0/).
