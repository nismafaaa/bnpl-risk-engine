# =============================================================================
# Tabby-Risk-Engine Dockerfile
# =============================================================================
# Multi-stage build for efficient production deployment
#
# Stages:
#   1. base: Python environment with system dependencies
#   2. builder: Install Python packages
#   3. development: Full environment for training
#   4. production: Slim image for inference
#
# Usage:
#   docker build -t tabby-risk-engine:latest .
#   docker build --target production -t tabby-risk-engine:prod .
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: Base image with system dependencies
# -----------------------------------------------------------------------------
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

# Set working directory
WORKDIR /app

# -----------------------------------------------------------------------------
# Stage 2: Builder - Install Python dependencies
# -----------------------------------------------------------------------------
FROM base as builder

# Install UV package manager
RUN pip install uv

# Copy dependency files
COPY requirements.txt pyproject.toml* ./

# Create virtual environment and install dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install core dependencies
RUN pip install --upgrade pip && \
    pip install \
    torch \
    lightgbm \
    pandas \
    numpy \
    scikit-learn \
    faker \
    tqdm \
    python-dateutil

# -----------------------------------------------------------------------------
# Stage 3: Development - Full environment for training
# -----------------------------------------------------------------------------
FROM base as development

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install additional dev dependencies
RUN pip install \
    jupyter \
    matplotlib \
    seaborn \
    pytest \
    black \
    ruff

# Copy application code
COPY --chown=appuser:appgroup . .

# Create directories
RUN mkdir -p data models logs && \
    chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose Jupyter port
EXPOSE 8888

# Default command: Start Jupyter
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# -----------------------------------------------------------------------------
# Stage 4: Production - Minimal image for inference
# -----------------------------------------------------------------------------
FROM base as production

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only necessary application code
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup models/ ./models/

# Create data directory for inference
RUN mkdir -p data logs && \
    chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; import lightgbm; print('healthy')" || exit 1

# Expose inference port
EXPOSE 8000

# Default command: Run inference server (placeholder)
CMD ["python", "-m", "http.server", "8000"]

# -----------------------------------------------------------------------------
# Stage 5: Airflow - For orchestration
# -----------------------------------------------------------------------------
FROM apache/airflow:2.7.3-python3.11 as airflow

# Switch to root for installations
USER root

# Install additional system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Switch back to airflow user
USER airflow

# Install Python dependencies
RUN pip install --no-cache-dir \
    torch \
    lightgbm \
    pandas \
    numpy \
    scikit-learn

# Copy DAGs
COPY --chown=airflow:root dags/ /opt/airflow/dags/

# Copy source code for DAG imports
COPY --chown=airflow:root src/ /opt/airflow/src/

# Environment variables for Airflow
ENV AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__CORE__EXECUTOR=LocalExecutor \
    PYTHONPATH="/opt/airflow/src:${PYTHONPATH}"
