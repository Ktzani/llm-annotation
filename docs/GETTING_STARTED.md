# Getting started

This guide installs the project, starts a local LLM server and runs a first annotation on the small example dataset in the repository.

## Requirements

- Python 3.11 to 3.14 and [Poetry](https://python-poetry.org/) 2.x.
- [Ollama](https://ollama.com/download) for local LLMs. The paper runs used Ollama 0.17.1; see [Deployment](DEPLOYMENT.md#ollama-version).
- An NVIDIA GPU for fine-tuning (cross-validation refuses to run without CUDA) and, in practice, for annotating full datasets. The paper used one 80 GB A100.
- Redis, only for the REST API's job queue (a local `redis-server` or `docker run -d -p 6379:6379 redis:7-alpine`).
- Docker (optional), for the GPU image and the human validation app.

## Install

```bash
git clone <repository-url>
cd llm-annotation
poetry install
```

PyTorch is installed from the CUDA 12.1 wheel index declared in `pyproject.toml`.

Run every command from the repository root: the entry points import `src.…` and use relative paths such as `src/api/experiments/` and `data/results/`.

## Environment

Copy `.env-example` to `.env` and fill in only what you need:

| Variable | When |
|---|---|
| `HUGGINGFACEHUB_API_TOKEN` / `HF_TOKEN` | gated Hugging Face weights (`transformers` provider) or the Inference API |
| `GROQ_API_KEY` | `groq` provider |
| `LOCAL_DATASETS_DIR` | local datasets outside `data/datasets/` |
| `ANNOTATION_RUN_ENV` | label written to the `run_env` column of annotations (default `vm`) |
| `HV_*` | human validation app; see [Human validation](HUMAN_VALIDATION.md#environment) |

`.env` is gitignored. Never commit real keys or access codes.

## Start Ollama and pull the models

```bash
ollama serve
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull deepseek-r1:8b
```

The Python side always connects to `http://localhost:11434` (`PROVIDER_CONFIGS` in `src/config/llms.py`). The server settings used in the paper are in [Deployment](DEPLOYMENT.md#ollama-server-settings).

## First annotation

The repository includes a small local dataset, `data/datasets/exemplo_tickets/`: 30 support tickets in three classes. Ready-made experiments for it are in `src/api/experiments/annotation/general_dataset/`.

1. Open `src/run_annotation.py` and set:
   ```python
   run_type = "dataset"
   experiment = "general_dataset/basico"
   ```
2. The example JSONs already write to `data/results` and cache to `data/.cache`. In your own experiment files, always set `results.dir` and `cache.dir`, because the schema defaults are machine-specific.
3. Run:
   ```bash
   poetry run python -m src.run_annotation
   ```

The run writes `data/results/exemplo_tickets/<timestamp>/annotations.csv` with one vote per model and text, plus `model_metrics.csv` when the dataset has labels.

`run_type = "single_text"` annotates only the first text with the first model and writes nothing. It is meant for checking the prompt and the connection.

## Consensus

Open `src/run_consensus.py`, set `dataset_name = "exemplo_tickets"` and add `results_dir="data/results"` to the `ConsensusConfig(...)` call, then:

```bash
poetry run python -m src.run_consensus
```

This writes `consensus/` and `summary/` inside the run folder. See [Annotation](ANNOTATION.md#consensus).

## Using the API instead

Every pipeline can also run as a job through the REST API. The API puts annotation and fine-tuning jobs in a single Redis queue, and a separate worker runs them one at a time, never in parallel, so start all three:

```bash
redis-server &
poetry run python -m src.api.worker &
poetry run uvicorn src.api.server:app --host 0.0.0.0 --port 8000

curl -X POST http://localhost:8000/annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/annotation/general_dataset/basico.json
curl http://localhost:8000/queue/
```

The request body is the same JSON as the experiment file. See [API](API.md).

## Next steps

- [Datasets](DATASETS.md): use Hugging Face or your own data.
- [Annotation](ANNOTATION.md): models, prompts, experiment files, consensus, two-phase and binary annotation.
- [Fine-tuning](FINE_TUNING.md): train RoBERTa on LLM labels or vote distributions.
- [Reproducing the paper](REPRODUCING_THE_PAPER.md).
