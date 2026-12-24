#!/bin/bash
# =============================================================
# docker-entrypoint.sh
#
# Behavior controlled by the ENABLE_ANNOTATION variable:
#   ENABLE_ANNOTATION=1  → starts Ollama + pull + preload of the models,
#                          then starts the API. Annotation mode.
#   ENABLE_ANNOTATION=0  → skips all Ollama steps and starts only the API.
#                          Fine-tuning mode (GPU 100% free).
#
# Both modes also start the job queue worker (one job at a time).
# With a mixed queue (annotation + fine-tuning), use ENABLE_ANNOTATION=1: the worker
# unloads the Ollama models from VRAM before each fine-tuning.
#
# CUDA_VISIBLE_DEVICES is set by docker-compose.yml via the
# GPU_IDS variable when the container starts.
# =============================================================
set -e

ENABLE_ANNOTATION="${ENABLE_ANNOTATION:-0}"

# ---- Models pulled on first startup -------------------------
# Overridable at startup: OLLAMA_ANNOTATION_MODELS="qwen3:8b llama3.1:8b deepseek-r1:8b"
# (do not use OLLAMA_MODELS: it is Ollama's native variable for the directory
# where the weights are stored)
if [ -n "$OLLAMA_ANNOTATION_MODELS" ]; then
    # shellcheck disable=SC2206
    OLLAMA_MODELS_TO_PULL=($OLLAMA_ANNOTATION_MODELS)
else
    OLLAMA_MODELS_TO_PULL=(
        "qwen3:8b"
        "llama3.1:8b"
        "deepseek-r1:8b"
    )
fi

if [ "$ENABLE_ANNOTATION" = "1" ] || [ "$ENABLE_ANNOTATION" = "true" ]; then
    echo "[entrypoint] ENABLE_ANNOTATION=1 → subindo Ollama (modo anotacao)"

    # ---- Start Ollama in the background ---------------------
    export OLLAMA_HOST="0.0.0.0:11434"
    export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-15}"
    export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
    export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
    export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-12288}"
    export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-24h}"

    echo "[entrypoint] Iniciando ollama serve em background..."
    # All ollama output (startup, model loading, access logs
    # [GIN] and the runner's verbose logs: slot/srv print_timing, prompt
    # cache, etc.) is kept OUT of `docker logs` — which then shows only
    # uvicorn (the API).
    #
    # By default the output is DISCARDED (/dev/null) so it does not pile up on
    # disk in a long run (the runner emits several lines per request).
    # To debug, start with OLLAMA_LOG=/root/.ollama/ollama.log and it
    # writes to a file (in the persistent volume). Inspect with:
    #   docker exec <container> tail -f /root/.ollama/ollama.log
    OLLAMA_LOG="${OLLAMA_LOG:-/dev/null}"
    if [ "$OLLAMA_LOG" = "/dev/null" ]; then
        echo "[entrypoint] Saida do ollama descartada (defina OLLAMA_LOG=<arquivo> para depurar)"
    else
        echo "[entrypoint] Logs do ollama em $OLLAMA_LOG (fora do docker logs)"
    fi
    ollama serve > "$OLLAMA_LOG" 2>&1 &
    OLLAMA_PID=$!

    # If the API dies, take ollama down with it (avoids an orphan)
    trap 'kill -TERM $OLLAMA_PID 2>/dev/null || true' EXIT

    # ---- Wait for ollama to be ready ------------------------
    echo "[entrypoint] Aguardando ollama responder em :11434..."
    for i in $(seq 1 60); do
        if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo "[entrypoint] Ollama pronto."
            break
        fi
        if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
            echo "[entrypoint] ERRO: ollama serve morreu antes de subir." >&2
            exit 1
        fi
        sleep 1
    done

    # ---- Pull the models (idempotent) -----------------------
    # Downloads the weights into the /root/.ollama volume. If already
    # there, the pull returns quickly.
    for model in "${OLLAMA_MODELS_TO_PULL[@]}"; do
        echo "[entrypoint] ollama pull $model"
        ollama pull "$model"
    done

    # ---- Limit CPU threads per model ------------------------
    # In a container, llama-server sees all the HOST cores
    # (e.g. 255) and creates too many threads for the container's CPU quota.
    # The quota is exceeded, the kernel pauses the threads and the GPU idles
    # waiting for the CPU (seen on RunPod: CPU 97%, GPU 29%, annotation 6x
    # slower). With the model 100% on the GPU, a few threads are enough.
    # Splits the real quota (cgroup) among the models, reserving 2 vCPUs
    # for the API. Writes PARAMETER num_thread into the Modelfile (same name and
    # same weights; does not change the answers).
    # Override: OLLAMA_NUM_THREAD=<n>; OLLAMA_NUM_THREAD=0 disables it.
    available_cpus() {
        local quota="" period=""
        if [ -r /sys/fs/cgroup/cpu.max ]; then
            read -r quota period < /sys/fs/cgroup/cpu.max
        elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
            quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
            period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        fi
        if [ -n "$quota" ] && [ "$quota" != "max" ] && [ "$quota" -gt 0 ]; then
            echo $(( quota / period ))
        else
            nproc
        fi
    }

    NUM_MODELS=${#OLLAMA_MODELS_TO_PULL[@]}
    AUTO_THREADS=$(( ($(available_cpus) - 2) / NUM_MODELS ))
    [ "$AUTO_THREADS" -lt 1 ] && AUTO_THREADS=1
    NUM_THREAD="${OLLAMA_NUM_THREAD:-$AUTO_THREADS}"

    if [ "$NUM_THREAD" != "0" ]; then
        echo "[entrypoint] num_thread=$NUM_THREAD por modelo ($(available_cpus) vCPUs / $NUM_MODELS modelos)"
        for model in "${OLLAMA_MODELS_TO_PULL[@]}"; do
            ollama show "$model" --modelfile | grep -v '^PARAMETER num_thread' > /tmp/Modelfile
            echo "PARAMETER num_thread $NUM_THREAD" >> /tmp/Modelfile
            ollama create "$model" -f /tmp/Modelfile > /dev/null
        done
    else
        echo "[entrypoint] OLLAMA_NUM_THREAD=0 → num_thread padrao do Ollama"
    fi

    # ---- Preload the models into VRAM -----------------------
    # A POST to /api/generate without a prompt loads the model into
    # memory. With OLLAMA_KEEP_ALIVE=24h, they stay resident.
    for model in "${OLLAMA_MODELS_TO_PULL[@]}"; do
        echo "[entrypoint] preload $model na VRAM"
        curl -s http://localhost:11434/api/generate \
            -d "{\"model\": \"$model\"}" > /dev/null
    done
else
    echo "[entrypoint] ENABLE_ANNOTATION=0 → Ollama NAO sera iniciado (modo fine-tuning, GPU 100% livre)"
fi

# ---- Allow alternative commands (bash, pytest...) -----------
if [ "$1" = "bash" ] || [ "$1" = "sh" ] || [ "$1" = "pytest" ]; then
    exec "$@"
fi

# ---- Job queue worker ---------------------------------------
# Runs, one at a time, the jobs the API enqueues in Redis (REDIS_URL, the redis
# service in docker-compose). Runs outside the API: uvicorn's --reload does not
# interrupt the running job. If the worker crashes, it restarts; the job that
# was running is marked failed. Its logs go to `docker logs`.
echo "[entrypoint] Iniciando o worker da fila de jobs..."
( while true; do
    python -m src.api.worker
    echo "[entrypoint] worker encerrou; reiniciando em 5 s" >&2
    sleep 5
done ) &

# ---- Start the API ------------------------------------------
echo "[entrypoint] Iniciando uvicorn na porta 8000..."
exec python -m uvicorn src.api.server:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload \
    --reload-dir src \
    --log-level info
