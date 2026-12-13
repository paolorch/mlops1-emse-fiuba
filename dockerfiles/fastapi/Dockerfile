# FIUBA - MLOps I - EMSE Argentina 2018
# Servicio de inferencia

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ml_deps /requirements.txt /tmp/requirements-ml.txt
COPY requirements.txt /tmp/requirements-api.txt

RUN python -m pip install --no-cache-dir \
    -r /tmp/requirements-ml.txt \
    -r /tmp/requirements-api.txt \
    && python -m pip check

COPY . .

EXPOSE 8800