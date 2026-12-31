# Deployment

Four ways to run the GPU work: a Docker image on a machine with NVIDIA GPUs, a native setup for GPU pods that cannot run Docker, a native setup for Linux GPU machines without root, or a plain local install (see [Getting started](GETTING_STARTED.md)). All of them run the API with its Redis job queue and worker (see [REST API](API.md#job-queue)). The human validation app is deployed separately; see [Human validation](HUMAN_VALIDATION.md#deployment).

## Contents

- [Docker on a GPU machine](#docker-on-a-gpu-machine)
- [GPU pods without Docker](#gpu-pods-without-docker)
- [Linux GPU machines without root](#linux-gpu-machines-without-root)
- [Ollama server settings](#ollama-server-settings)
- [Ollama version](#ollama-version)
- [Moving data to and from a server](#moving-data-to-and-from-a-server)
- [Compute used in the paper](#compute-used-in-the-paper)

## Docker on a GPU machine

`docker/Dockerfile` builds an image with CUDA 12.1, Python 3.11, the project dependencies and Ollama. `docker/docker-compose.yml` runs it with one or more GPUs, next to a `redis` service that holds the job queue. The container's entrypoint starts the worker (restarting it if it exits) and then the API.

```bash
docker build -f docker/Dockerfile -t llm-annotation:latest .

# Annotation: start Ollama, pull and preload the three models, then the API
ENABLE_ANNOTATION=1 GPU_IDS=0 PORT=8000 OLLAMA_PORT=11434 \
  docker compose -p gpu0 -f docker/docker-compose.yml up -d

# Fine-tuning only: API without Ollama, leaving the GPU free
ENABLE_ANNOTATION=0 GPU_IDS=0 PORT=8000 \
  docker compose -p gpu0 -f docker/docker-compose.yml up -d
```

| Variable | Default | Meaning |
|---|---|---|
| `GPU_IDS` | `0` | GPUs given to the container (`0`, `0,1`, `all`) |
| `CUDA_DEVICE_IDS` | `0` | `CUDA_VISIBLE_DEVICES` inside the container |
| `PORT` | 8000 | API port on the host |
| `OLLAMA_PORT` | 11434 | Ollama port on the host |
| `ENABLE_ANNOTATION` | 0 | 1 starts Ollama, pulls and preloads the models |
| `OLLAMA_ANNOTATION_MODELS` | `qwen3:8b llama3.1:8b deepseek-r1:8b` | models to pull and preload |
| `OLLAMA_NUM_THREAD` | derived from the container's CPU quota | CPU threads per model; 0 disables the limit |
| `OLLAMA_LOG` | `/dev/null` | Ollama log file |
| `OLLAMA_*` | see below | server settings |

Use a different `-p <project>` and `PORT` for each container to run one per GPU. Each project gets its own Redis, so each GPU has its own queue.

- `data/` is mounted at `/app/data`. The working directory is `/app`, so the experiment files' `data/results` and `data/.cache` point to the mounted folder.
- `src/` is mounted too, so code changes apply without rebuilding. The API runs with `--reload` and restarts on a change; the worker does not, so a running job is not interrupted, and job code changes apply when the container restarts.
- Ollama models are kept in the named volume `ollama_models`; the queue and the job history in `<project>_redis_data`.
- With a mixed queue (annotation and fine-tuning), start with `ENABLE_ANNOTATION=1`: the worker unloads the Ollama models before each fine-tuning job.
- Rebuild the image after updating from a version without the queue, since the `redis` package is a new dependency.

Useful commands:

```bash
docker compose -p gpu0 -f docker/docker-compose.yml logs -f      # API and worker
curl -s localhost:8000/queue/                                      # running and queued jobs
docker compose -p gpu0 -f docker/docker-compose.yml down
docker compose -p gpu0 -f docker/docker-compose.yml run --rm llm-annotation pytest   # entrypoint passes bash, sh and pytest through
```

## GPU pods without Docker

Some GPU cloud pods are unprivileged containers where Docker cannot run. `scripts/runpod_setup.sh` installs everything natively and is idempotent, so it can run on a new or restarted pod:

- pyenv with Python 3.11.9;
- Poetry;
- Ollama 0.17.1;
- the three models, with a per-model CPU thread limit;
- Redis.

It then starts Ollama, Redis, the worker and the API in `tmux` sessions (`ollama`, `redis`, `worker`, `api`). Persistent files live in `/workspace`; Redis keeps the queue in `/workspace/redis/<pod id>`, one folder per pod.

```bash
bash /workspace/runpod_setup.sh                    # annotation (default)
MODO=finetuning bash /workspace/runpod_setup.sh    # API without Ollama on the GPU
GPU=0 OLLAMA_NUM_THREAD=8 bash /workspace/runpod_setup.sh
```

Edit `REPO_URL` at the top of the script to point to your copy of the repository. Expose port 8000 in the provider's panel. The script sets `ANNOTATION_RUN_ENV=runpod`, which is written to the `run_env` column of the annotations. On pods with a throttled CPU quota, limiting threads per model (`OLLAMA_NUM_THREAD`) keeps Ollama from stalling.

`scripts/runpod_auto_stop.sh` stops the pod (stop, not terminate) once the queue is empty, so a pod can be left running a batch of queued jobs. It checks `GET /queue/` every five minutes and never stops the pod while the API or Redis is unreachable:

```bash
tmux new-session -d -s watch "bash /workspace/llm-annotation/scripts/runpod_auto_stop.sh"
```

## Linux GPU machines without root

`scripts/lab_setup.sh` follows the same steps on a physical Linux machine with an NVIDIA GPU where the user may not have root. Everything goes under `BASE_DIR` (default `~/llm`): pyenv, Poetry, Ollama 0.17.1 and its models, and Redis. With `sudo`, Redis and the build libraries come from apt; without it, Redis is compiled from source, which needs only `gcc` and `make`. The processes run in the same four `tmux` sessions, and the API listens on `API_PORT` (default 8001).

```bash
bash lab_setup.sh                                  # annotation (default)
MODO=finetuning bash lab_setup.sh                  # API without Ollama on the GPU
BASE_DIR=~/llm BRANCH=main GPU=0 API_PORT=8001 bash lab_setup.sh
```

Its defaults target binary annotation on a 48 GB GPU: the model list at the top of the script, `OLLAMA_NUM_PARALLEL=15` and a 6,000-token context. If a system Ollama already holds port 11434, the script stops with instructions instead of starting a second one.

## Ollama server settings

The paper runs used these server settings (the defaults of `docker-compose.yml` and of the pod setup):

```bash
OLLAMA_NUM_PARALLEL=15 \
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_CONTEXT_LENGTH=12288 \
OLLAMA_KEEP_ALIVE=24h \
ollama serve
```

- `OLLAMA_NUM_PARALLEL` must be at least the experiment's `max_concurrent_texts`, because each text sends one request to every model at the same time.
- The 12,288-token context leaves room for reasoning traces.
- The 8-bit KV cache (`q8_0`) and flash attention reduce memory use, so the three 8B models fit on one 80 GB GPU.

Preloading avoids timing the first load:

```bash
curl http://localhost:11434/api/generate -d '{"model": "qwen3:8b"}'
curl http://localhost:11434/api/generate -d '{"model": "llama3.1:8b"}'
curl http://localhost:11434/api/generate -d '{"model": "deepseek-r1:8b"}'
```

## Ollama version

Pin Ollama to **0.17.1** to reproduce the paper. Later versions changed how reasoning ("thinking") output is handled for DeepSeek-R1, which changes what the parser receives. The pod script pins this version; the Dockerfile installs the latest one, so pin it there as well if you rebuild the image.

## Moving data to and from a server

Results live under `data/results/<dataset>/<date>/`. Copy whole run folders, for example:

```bash
scp -r data/results/books <host>:<path>/llm-annotation/data/results/
scp -r <host>:<path>/llm-annotation/data/results/books/<date>/finetuning ./data/results/books/<date>/
```

Fine-tuning deletes checkpoint weights at the end and keeps each fold's final weights in `final_model/` (about 0.5 GB per fold for RoBERTa-base). A fine-tuning config with `export_dir` also writes a copy of each finished run without weights, which is small enough to move around.

On pods set up with `scripts/runpod_setup.sh`, that copy is also sent with rclone to `RESULTS_REMOTE` (default `gdrive:llm-annotation/results_corrected`); with Google Drive for desktop it then syncs to your computer. The rclone config lives on the volume, so all pods sharing it use the same one. Set it up once from any pod. Upload failures are only logged, and the files stay on the volume.

```bash
rclone config    # new remote "gdrive", type drive, scope drive.file, no web browser: run on your computer the `rclone authorize` command it prints
rclone mkdir gdrive:llm-annotation/results_corrected/<dataset>/<date>/finetuning    # once per dataset, before parallel pods upload
```

`src/utils/clean_checkpoints.py` removes leftover weights from older runs.

## Compute used in the paper

All GPU work ran on NVIDIA A100 80 GB GPUs.

- **Annotation:** the three models were served together by one Ollama instance on one GPU, with 15 concurrent documents per model. Each text was annotated once per model.
- **Fine-tuning:** five folds were trained in parallel on one GPU. A ten-fold run took about 16 hours for Books and 18 hours for DBLP. The 22 runs of the five targets derived from votes alone took about 400 GPU-hours. The six Restricted runs (60 fits, on three GPUs) took about 104 more.
