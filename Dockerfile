# RepoViva API & UI container image (single modular application)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ARG GITLEAKS_VERSION=8.30.1
ARG GITLEAKS_SHA256=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb

# git is required for safe shallow cloning and commit-pinned security scans.
# curl and ca-certificates are used to download Gitleaks; tar is kept (dpkg depends on it).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && curl -fsSL -o /tmp/gitleaks.tar.gz \
        "https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/gitleaks_${GITLEAKS_VERSION}_linux_x64.tar.gz" \
    && echo "${GITLEAKS_SHA256}  /tmp/gitleaks.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/gitleaks.tar.gz -C /usr/local/bin gitleaks \
    && chmod +x /usr/local/bin/gitleaks \
    && rm -f /tmp/gitleaks.tar.gz \
    && apt-get purge -y --auto-remove curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Install CPU-only PyTorch first to avoid ~2-3 GB of unused NVIDIA CUDA wheels on Linux.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir semgrep==1.189.0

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
