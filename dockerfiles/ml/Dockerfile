# FIUBA - CEIA | Operaciones de Aprendizaje Automático I
# Proyecto: MLOps I - EMSE Argentina 2018
# Alumno: André Paolo Rojas Chacón
# Docente: Facundo Adrián Lucianna
# Versión: 0.1.0

FROM python:3.12-slim

WORKDIR /proyecto

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/proyecto/airflow/dags \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=1

# Soporte OpenMP requerido por XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir \
    -r /tmp/requirements.txt \
    && python -m pip check

CMD ["python"]