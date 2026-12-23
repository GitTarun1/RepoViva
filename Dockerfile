# RepoViva API & UI container image (single modular application)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# git is required for safe shallow cloning and commit-pinned security scans.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY migrations/ ./migrations/
COPY scanner_configs/ ./scanner_configs/
COPY eval_data/ ./eval_data/
COPY pyproject.toml ./pyproject.toml

RUN useradd --create-home --shell /bin/bash repoviva \
    && chown -R repoviva:repoviva /app
USER repoviva

EXPOSE 8000 8501

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
