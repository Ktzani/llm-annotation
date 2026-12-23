# LLM Annotation

A framework for labeling text with several open LLMs, studying where they disagree, auditing their votes with human readers and training classifiers on the result.

It is the code behind a paper on what majority voting discards. Three LLMs vote on every document. When two agree and one dissents, the framework keeps the dissenting vote, asks readers whether it recovers a label the majority missed, and tests whether a student trained on vote proportions learns which alternative fits which text.

## What it does

```
 dataset ──► LLM annotation ──► consensus ──► fine-tuning ──► analyses
 (HF Hub     (Ollama, HF,       (majority,     (RoBERTa on      (paired tests,
  or local)   Groq; N votes      vote patterns, majority, votes  top-k, pairing
              per text)          agreement)     or controls)     AUROC, calibration)
                                      │
                                      └──► human validation (blind, round-based web app)
```

- **Annotation:** any number of LLMs label each text zero-shot or few-shot, through Ollama, local Hugging Face weights, the Hugging Face Inference API or Groq. Answers are parsed into class indices, with invalid answers kept as `-1`. Runs checkpoint and resume.
- **Consensus:** majority and other resolution strategies, vote patterns (unanimous, split, all distinct, invalid), pairwise agreement, Cohen's and Fleiss' κ.
- **Two-phase annotation:** a lightweight classifier narrows the class list to the top-k candidates before the LLMs answer.
- **Binary annotation:** for many-class or multi-label tasks, each model answers yes or no for every class, with one prompt per class.
- **Fine-tuning:** cross-validated training of a Hugging Face classifier on:
  - the majority label;
  - the distribution of votes;
  - control targets (label smoothing, random minority, permuted minority).

  Test sets use benchmark labels, and texts that leak from training are removed.
- **Evaluation:** paired fold-level comparisons with the Nadeau–Bengio correction, seed consolidation, within-block pairing AUROC, top-k outcomes and calibration by agreement stratum.
- **Human validation:** a web app for blind audits in rounds. It handles stratified incremental sampling, two-stage judgments, ordered outcome rules, a stratified estimator with a precision-based stopping rule and email notifications.
- **REST API:** annotation, binary annotation, consensus and fine-tuning as jobs, with the same JSON files used by the scripts. Annotation and fine-tuning jobs share a single Redis queue, and a separate worker runs them one at a time, never in parallel.

## Quick start

```bash
git clone <repository-url>
cd llm-annotation
poetry install

ollama serve &
ollama pull qwen3:8b && ollama pull llama3.1:8b && ollama pull deepseek-r1:8b

# Annotate the bundled example dataset: set run_type = "dataset" and
# experiment = "general_dataset/basico" in src/run_annotation.py, then:
poetry run python -m src.run_annotation
```

See [Getting started](docs/GETTING_STARTED.md) for the full walkthrough.

Entry points are scripts in `src/` configured by variables at the top of `main()`, run from the repository root:

| Script | Runs |
|---|---|
| `src/run_annotation.py` | LLM annotation (`mode = "multiclass"` or `"binary"`) |
| `src/run_consensus.py` | consensus over an annotation run (multiclass or binary) |
| `src/run_two_phase_annotation.py` | two-phase annotation |
| `src/run_fine_tunning.py` | fine-tuning |
| `src/run_instance_selection.py` | BiO-IS instance selection |
| `src/run_perspectivism.py` | one-row-per-vote dataset |
| `src/run_human_validation.py` | human validation app and legacy spreadsheet rounds |

Run any of them with `poetry run python -m src.<script>`. The same pipelines are available through the [REST API](docs/API.md).

## Documentation

| Guide | Contents |
|---|---|
| [Getting started](docs/GETTING_STARTED.md) | install, environment, first annotation |
| [Datasets](docs/DATASETS.md) | Hugging Face and local datasets, folds, text identity |
| [Annotation](docs/ANNOTATION.md) | models, prompts, experiment files, invalid answers, consensus, two-phase and binary annotation, BiO-IS |
| [Fine-tuning](docs/FINE_TUNING.md) | training targets, pipeline, outputs, evaluation modules, statistics |
| [Human validation](docs/HUMAN_VALIDATION.md) | audit protocol, web app, deployment, outputs |
| [REST API](docs/API.md) | job queue, worker, routes, examples, cancelling |
| [Deployment](docs/DEPLOYMENT.md) | Docker on GPU machines, GPU pods and machines without root, Ollama settings, compute |
| [Reproducing the paper](docs/REPRODUCING_THE_PAPER.md) | experiment files and steps behind each result |

## Repository layout

```
src/
  run_*.py                      entry points
  config/                       models, prompts, datasets, consensus, class filter, BiO-IS, human validation
  systems/
    llm_annotation_system/      annotation, response parsing, cache, consensus, vote distributions
    class_filter_system/        two-phase annotation
    instance_selection_system/  BiO-IS
    fine_tune_system/           training, calibration, evaluation and comparison modules
    human_validation_system/    sampling, estimation, outputs and the web app
  api/                          FastAPI server, job queue and worker, schemas, services
    experiments/                experiment JSON files (annotation, binary_annotation, consensus, fine_tuning)
  notebooks/                    analysis notebooks (mq/ holds the results analyses)
  utils/                        data loading, text ids, local datasets, helpers
scripts/                        standalone analyses and the setup of GPU pods and machines
tests/                          tests (human validation, job queue, binary annotation)
docker/                         GPU image, human validation image, compose files
data/                           datasets, cache and results (gitignored, except one example dataset)
docs/                           documentation
```

## Requirements

- Python 3.11–3.14 and Poetry 2.x.
- Ollama for local LLMs; the paper used version 0.17.1.
- Redis for the REST API's job queue (not needed by the scripts).
- An NVIDIA GPU with CUDA for fine-tuning.

## Data and models

The datasets come from a public text classification benchmark on the Hugging Face Hub (`waashk/*`), whose dataset cards declare the MIT license. The LLMs keep their own licenses:
- Qwen3: Apache 2.0;
- DeepSeek-R1-0528-Qwen3-8B: MIT;
- Llama 3.1: Llama 3.1 Community License.

RoBERTa-base is MIT.
