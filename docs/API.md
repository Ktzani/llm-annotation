# REST API

A FastAPI server runs annotation, binary annotation, consensus and fine-tuning as jobs. The request bodies are the same JSON files used by the scripts, so an experiment can move between the two without changes.

The human validation app is a separate server; see [Human validation](HUMAN_VALIDATION.md#routes).

## Contents

- [Job queue](#job-queue)
- [Starting the server](#starting-the-server)
- [Routes](#routes)
- [Examples](#examples)
- [Cancelling](#cancelling)
- [Notes](#notes)

## Job queue

Annotation, binary annotation and fine-tuning use the GPU, and each job already parallelizes until it fills the GPU memory (for example, `max_concurrent_texts` texts at once in an annotation). Jobs therefore run **one at a time, never in parallel**. All three kinds share a single queue: two annotations never run together, nor two fine-tuning jobs, nor an annotation and a fine-tuning job. A fine-tuning job submitted during an annotation waits for the annotation to end, and the other way round.

- The API only validates the request, stores the job's status and puts it in a single FIFO queue in Redis (`status: "queued"`).
- A separate worker process (`python -m src.api.worker`) takes the next job, runs it and records its progress. A lock in Redis keeps a second worker from consuming the same queue.
- Several experiments can be submitted at once. Each stays `queued` until the previous one ends.
- Job status lives in Redis, so it survives restarts of the API and of the worker.
- Before each fine-tuning job, the worker unloads the Ollama models from GPU memory.
- Consensus is short and runs on the CPU, so it does not go through the queue: it runs inside the API.
- Only the API uses the queue. The scripts (`src/run_*.py`) run directly, so a script started while the worker is running a job competes with it for the GPU.

`GET /queue/` shows the running job, the queued jobs in order and whether the worker is alive. `active` is the number of jobs still to finish (running plus queued).

## Starting the server

Three processes, from the repository root:

```bash
redis-server                                                     # or: docker run -d -p 6379:6379 redis:7-alpine
poetry run python -m src.api.worker                              # runs the queued jobs
poetry run uvicorn src.api.server:app --host 0.0.0.0 --port 8000 # receives and queues them
```

`REDIS_URL` sets the Redis address (default `redis://localhost:6379/0`). Without Redis, the routes that use the queue answer 503. Interactive docs are at `http://localhost:8000/docs`. The Docker image and the setup scripts start all three; see [Deployment](DEPLOYMENT.md).

Routes end with a slash (`/annotation/`); without it, FastAPI answers with a redirect.

## Routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | service info and route list |
| GET | `/health` | health check |
| GET | `/datasets/` | registered datasets, including local ones |
| GET | `/queue/` | running job, queued jobs and worker status |
| POST | `/annotation/` | queue an annotation; body = annotation experiment JSON. With an enabled `class_filter` block, runs two-phase annotation |
| GET | `/annotation/` | list annotation jobs, multiclass and binary |
| GET | `/annotation/{id}` | status, queue position, progress and results |
| POST | `/annotation/{id}/cancel` | cancel an annotation, queued or running (also for binary annotation) |
| DELETE | `/annotation/{id}` | remove a finished job from the list |
| POST | `/binary-annotation/` | queue a binary annotation (yes/no per class); body = binary experiment JSON |
| POST | `/binary-annotation/consensus` | apply consensus to a binary annotation run; status at `/consensus/{id}` |
| POST | `/consensus/` | apply consensus to an annotation run |
| GET | `/consensus/` | list consensus jobs |
| GET | `/consensus/{id}` | status |
| DELETE | `/consensus/{id}` | remove from the list |
| POST | `/fine-tuning/` | queue a fine-tuning job; body = fine-tuning experiment JSON |
| GET | `/fine-tuning/` | list fine-tuning jobs |
| GET | `/fine-tuning/{id}` | status |
| POST | `/fine-tuning/{id}/cancel` | cancel a fine-tuning job, queued or running |
| DELETE | `/fine-tuning/{id}` | remove a finished job from the list |

Queued jobs move through `queued`, `running` and then `completed`, `failed` or `cancelled`, with `cancelling` in between when a running job is cancelled. While a job waits, its `message` shows its position (`Na fila (posição 2 de 3)`) and warns when no worker is running. Consensus jobs start as `pending`.

## Examples

```bash
# Annotation
curl -X POST http://localhost:8000/annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/annotation/final_experiments/02_books.json

# Binary annotation
curl -X POST http://localhost:8000/binary-annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/binary_annotation/exemplo_tickets.json

# Consensus
curl -X POST http://localhost:8000/consensus/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/consensus/final_experiments/02_books.json

# Fine-tuning
curl -X POST http://localhost:8000/fine-tuning/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/fine_tuning/final_experiments/02_books_regime_soft_labels.json

# Status and queue
curl http://localhost:8000/annotation/<id>
curl http://localhost:8000/queue/
```

`src/api/examples/api_examples.py` has the same calls with `requests`.

The consensus body is:

```json
{"dataset_name": "books", "results_dir": "/app/data/results", "specific_date": "2026-09-13_07-19-54",
 "consensus_threshold": 0.8, "consensus_strategy": "majority_vote", "categories": null}
```

The binary consensus body is the same without `categories`; `specific_date` is the run folder inside `<dataset>/binary/`.

## Cancelling

A queued job leaves the queue at once (`cancelled`). A running job goes to `cancelling`, and the worker interrupts it within about two seconds:

- **Annotation and binary annotation:** the model calls stop (Ollama stops generating; the models stay loaded) and the answers already received are saved to the checkpoint. Starting the same experiment again resumes from it. For two-phase runs, set `class_filter.resume_from` to the run's timestamp.
- **Fine-tuning:** training runs in a separate process. Cancelling kills it and its fold processes, which frees the GPU. The run folder keeps what was already written, and `resume_from` can continue it.
- **Consensus:** cannot be cancelled. It is short.

## Notes

- The worker runs outside the API, so the API's `--reload` does not interrupt a running job. Code changes reach the jobs only after the worker restarts.
- If the worker dies during a job (for example, the machine restarts), that job is marked `failed` when the worker starts again. Resubmit it; for fine-tuning, `resume_from` reuses the finished folds.
- The annotation checkpoint is per dataset, so the queue also keeps two annotations of the same dataset from mixing their checkpoints.
- Consensus job state is kept in memory and is lost when the API restarts. Results on disk are not affected.
