# Reproducible Docker container for E-Means-Guided Data Selection (CPU/GPU compatible)
# Note: Google Colab + Google Drive remains the primary execution environment.
# Tested versions: Python 3.10, PyTorch 2.5.1+cu121, faiss-cpu 1.16.0, transformers 4.46.3, peft 0.21.3, mlflow 3.18.0

FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    USE_TF=0 \
    USE_TORCH=1 \
    TRANSFORMERS_NO_TF=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/
COPY reports/ ./reports/
COPY README.md ./

# Verify unit tests at build time (fast, offline)
RUN pytest -q tests/

CMD ["python", "scripts/run_pilot.py", "--config", "configs/pilot.yaml", "--stage", "stage1"]
