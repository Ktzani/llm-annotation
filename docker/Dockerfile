# ============================================================
# llm-annotation — Docker image with GPU support (CUDA 12.1)
# ============================================================
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# --- build variables ---
ARG PYTHON_VERSION=3.11.9
ARG POETRY_VERSION=2.2.1

# --- runtime variables ---
# Default GPU: 0. Override at run time:
#   docker run -e GPU_ID=3 ...
ENV GPU_ID=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/app/data/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1 \
    PATH="/root/.local/bin:$PATH"

# --- system dependencies ---
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        git \
        build-essential \
        libssl-dev \
        libffi-dev \
        # pciutils: needed for the Ollama installer to detect the GPU
        pciutils \
        # zstd: used by the Ollama installer to extract the package
        zstd \
        # needed to compile Python extensions
        python3-dev \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION%.*} \
        python${PYTHON_VERSION%.*}-distutils \
        python${PYTHON_VERSION%.*}-venv \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python${PYTHON_VERSION%.*} \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION%.*} 1 \
    && update-alternatives --install /usr/bin/python  python  /usr/bin/python${PYTHON_VERSION%.*} 1 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# --- Ollama ---
# Installs the ollama binary. Models are NOT downloaded here — they are
# pulled on first start by the entrypoint and persist in the volume mounted
# at /root/.ollama (see docker-compose.yml).
RUN curl -fsSL https://ollama.com/install.sh | sh

# --- Poetry ---
RUN curl -sSL https://install.python-poetry.org | python3 - --version ${POETRY_VERSION}

# --- working directory ---
WORKDIR /app

# --- copy only the dependency files first (layer cache) ---
COPY pyproject.toml poetry.lock* ./

# --- install dependencies (without the package itself yet) ---
# The "pytorch" source with CUDA 12.1 is already declared in pyproject.toml
RUN poetry install --no-root --no-directory

# --- copy the rest of the project ---
COPY . .

# --- install the package (src/) ---
RUN poetry install --only-root

# --- data directories (mounted as volumes in production) ---
RUN mkdir -p /app/data/results /app/data/.cache

# --- entrypoint script: applies CUDA_VISIBLE_DEVICES before starting the API ---
RUN mv /app/docker/docker-entrypoint.sh /docker-entrypoint.sh \
    && chmod +x /docker-entrypoint.sh
 
EXPOSE 8000
 
ENTRYPOINT ["/docker-entrypoint.sh"]
