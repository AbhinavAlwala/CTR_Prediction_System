FROM nvidia/cuda:12.1-runtime-ubuntu22.04

LABEL maintainer="ml-platform@example.com"
LABEL description="CTR Prediction API Server"

ENV PYTHON_VERSION=3.11
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-dev \
    python3-pip \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1
RUN python3 -m pip install --upgrade pip setuptools wheel

WORKDIR /app

COPY pyproject.toml poetry.lock* ./
RUN python3 -m pip install poetry && \
    poetry config virtualenvs.create false && \
    poetry install --no-dev --no-interaction --no-ansi

COPY . .

RUN python3 -m pip install --no-cache-dir "uvicorn[standard]" gunicorn

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["python3", "-m", "uvicorn", "inference.online.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]
