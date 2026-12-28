# LLM annotation

Several LLMs label each text independently. Each answer is parsed into a class index, with `-1` for an invalid answer. The votes are then combined by a consensus step. Two-phase annotation, derived datasets and instance selection build on the same outputs. Binary annotation asks yes or no for each class instead.

Code: `src/systems/llm_annotation_system/` (annotation, consensus, derived datasets, binary annotation in `binary_annotation/`), `src/systems/class_filter_system/` (two-phase annotation), `src/systems/instance_selection_system/` (BiO-IS).

## Contents

- [Models and providers](#models-and-providers)
- [Prompts](#prompts)
- [Experiment files](#experiment-files)
- [Running an annotation](#running-an-annotation)
- [Checkpoints and resuming](#checkpoints-and-resuming)
- [Invalid answers](#invalid-answers)
- [Outputs](#outputs)
- [Alternative decoding parameters](#alternative-decoding-parameters)
- [Consensus](#consensus)
- [Two-phase annotation](#two-phase-annotation)
- [Binary annotation](#binary-annotation)
- [Derived datasets](#derived-datasets)
- [Instance selection (BiO-IS)](#instance-selection-bio-is)

## Models and providers

Models are registered in `LLM_CONFIGS` (`src/config/llms.py`), keyed by a short name used in experiment files:

```python
LLM_CONFIGS["qwen3-8b"] = {
    "provider": "ollama",
    "model_name": "qwen3:8b",
    "params": {},                       # empty = Ollama defaults
    "alternative_params": {"alt1": {...}},
    "binary_params": {"reasoning": False},  # optional, binary annotation only
}
```

| Provider | Runs | Notes |
|---|---|---|
| `ollama` | locally, through an Ollama server at `http://localhost:11434` | used in the paper |
| `transformers` | locally, Hugging Face weights on GPU/CPU | a token is needed only for gated weights |
| `huggingface` | Hugging Face Inference API | needs `HUGGINGFACEHUB_API_TOKEN`; consumes credits |
| `groq` | Groq API | needs `GROQ_API_KEY` |

Ollama parameters accepted in `params`: `temperature`, `num_predict`, `top_p`, `top_k`, `stop`, `reasoning`.

The paper uses three models through Ollama, with `params: {}`:

| Key | Ollama model | Default decoding (temperature, top-k, top-p, repeat penalty) |
|---|---|---|
| `qwen3-8b` | `qwen3:8b` | 0.6, 20, 0.95, 1.0 |
| `deepseek-r1-8b` | `deepseek-r1:8b` (DeepSeek-R1-0528-Qwen3-8B) | 0.6, 40, 0.95, 1.1 |
| `llama3.1-8b` | `llama3.1:8b` | 0.8, 40, 0.90, 1.1 |

The decoding values are the models' defaults in Ollama, not settings of this project.

`binary_params` applies only to [binary annotation](#binary-annotation). Qwen3 and DeepSeek-R1 use it to turn their thinking mode off there; multiclass annotation, including the paper runs, keeps each model's default.

## Prompts

`prompt_type` selects a template from `src/config/prompts.py`:

| `prompt_type` | Template |
|---|---|
| `base` | `BASE_ANNOTATION_PROMPT` |
| `few_shot` | `FEW_SHOT_PROMPT`; needs `annotation.few_shot_examples` |
| `chain_of_thought` | `COT_PROMPT`; expects a final `CLASSIFICATION:` line |
| `simpler` | `SIMPLER_PROMPT`; used in the paper |

A non-empty `custom_prompt` replaces the template. Templates can use these placeholders:

| Placeholder | Filled with |
|---|---|
| `{description}` | the dataset's `prompt` field, e.g. `Book Review` |
| `{description_lower}` | the same, lowercased |
| `{categories}` | one class per line, as `- 0: children` |
| `{examples}` | few-shot examples (few-shot only) |
| `{text}` | the text |

The paper's template (`simpler`):

```
{description}: {text}. Based on the content of the {description_lower} provided, which of the following categories would it best fit under: {categories}? Just select one of these options. No explanation required. Just the category number.
```

## Experiment files

An annotation run is described by a JSON file, by convention under `src/api/experiments/annotation/`. The same JSON is the body of `POST /annotation/`. The schema is `AnnotationRequest` (`src/api/schemas/annotation_experiment/`); unknown keys are ignored.

```json
{
  "dataset_name": "books",
  "dataset_config": {"hf_file": "data.parquet", "sample_size": null, "random_state": 42, "remove_texts": true},
  "models": ["deepseek-r1-8b", "qwen3-8b", "llama3.1-8b"],
  "prompt_type": "simpler",
  "custom_prompt": "",
  "annotation": {
    "num_repetitions_per_llm": 1,
    "use_alternative_params": false,
    "model_strategy": "parallel",
    "rep_strategy": "parallel",
    "max_concurrent_texts": 15,
    "keep_alive": "24h"
  },
  "cache": {"enabled": false, "dir": "data/.cache"},
  "results": {"intermediate": 100, "dir": "data/results"}
}
```

| Key | Meaning |
|---|---|
| `dataset_name`, `dataset_config` | which data to annotate; see [Datasets](DATASETS.md#choosing-files-and-samples) |
| `models` | keys of `LLM_CONFIGS` |
| `prompt_type`, `custom_prompt` | see [Prompts](#prompts) |
| `annotation.num_repetitions_per_llm` | answers per model and text; per-model majority goes to `<model>_consensus` |
| `annotation.model_strategy`, `rep_strategy` | `parallel` or `sequential`, across models and across repetitions |
| `annotation.max_concurrent_texts` | texts in flight at once; each text queries all models, so this is also the number of concurrent requests per model |
| `annotation.keep_alive` | how long Ollama keeps the models loaded |
| `annotation.use_alternative_params` | see [Alternative decoding parameters](#alternative-decoding-parameters) |
| `annotation.few_shot_examples` | `[{"text": ..., "category": ...}]`, for `few_shot` |
| `cache.enabled`, `cache.dir` | response cache; disabled in the paper |
| `results.dir` | root of the results; always set it, because the schema default is machine-specific |
| `results.intermediate` | checkpoint flush interval, in texts |
| `class_filter` | two-phase annotation; see [Two-phase annotation](#two-phase-annotation) |

Folders:
- `final_experiments/`: the paper runs. `02_books`, `03_dblp` and `09_agnews` annotate the full collections; the `smoke` files use 300 texts. They use `data/results` and `data/.cache`.
- `fatorial/`: the repeated runs used to study run-to-run variation.
- `general_dataset/`: examples for a local dataset.

Binary annotation experiments live in `src/api/experiments/binary_annotation/`; see [Binary annotation](#binary-annotation).

## Running an annotation

Script: set `run_type` and `experiment` in `src/run_annotation.py`, then run it.

```python
mode = "multiclass"                         # "binary" for binary annotation
run_type = "dataset"                        # or "single_text" for a quick check
experiment = "final_experiments/02_books"   # path under src/api/experiments/annotation/, without .json
```

```bash
poetry run python -m src.run_annotation
```

API: `POST /annotation/` with the JSON as body. The job enters the API's single queue and waits for any job ahead of it, annotation or fine-tuning, since jobs run one at a time; see [API](API.md#job-queue).

Before the first timed call, each model receives one warm-up request that is discarded. Per-text latency goes to `<model>_annotation_time_sec`.

## Checkpoints and resuming

Annotations are appended to a checkpoint every `results.intermediate` texts, at `<results.dir>/<dataset>/intermediate.csv`. A run skips the `text_id`s already in that file, so an interrupted or cancelled run resumes where it stopped. At the end, the whole checkpoint becomes the run's `annotations.csv`.

The checkpoint is **per dataset, not per run**. Before a fresh annotation of a dataset that was annotated before, move `intermediate.csv` away, or its rows will be merged into the new run.

## Invalid answers

`src/systems/llm_annotation_system/core/response_processor.py` turns each answer into a class index:

1. An empty answer is invalid.
2. If the answer has a `CLASSIFICATION:` line, only the text after it is used.
3. The text is read as an integer; otherwise the first integer in it is used. No integer means invalid.
4. An integer outside the valid classes is invalid.

An exception during the model call also gives an invalid answer. Invalid answers are stored as `-1`; the raw answer text is not kept. In the paper, DeepSeek-R1 gave 209 invalid answers in Books, 161 in DBLP and 283 in AGNews, and Llama 3.1 gave 2 in Books.

## Outputs

`<results.dir>/<dataset>/<YYYY-MM-DD_HH-MM-SS>/`:

- `annotations.csv`:
  - `text_id`, `text`, `text_len`, and `run_env` in newer runs;
  - for each model `<m>`: `<m>_rep1` (and more `_repN`), `<m>_rep1_conf`, `<m>_consensus`, `<m>_consensus_score`, `<m>_annotation_time_sec`;
  - `ground_truth`.
  The confidence columns stay empty with Ollama, which runs without log-probabilities.
- `model_metrics.csv`: per model, `accuracy`, `f1_macro`, `precision_macro` and `recall_macro` on valid answers, plus `coverage`, `error_rate` and `invalid_predictions_rate`.

Later steps add `consensus/`, `summary/`, `perspectivismo/`, `instance_selection/` and `finetuning/` to the same folder.

## Alternative decoding parameters

Each model can define variants in `alternative_params`. `annotation.use_alternative_params` chooses which ones run. Variant N runs under the name `<model>_altN`, which is also its column prefix. `"base"` means the normal `params`.

| Value (with `models: ["llama3.1-8b", "qwen3-8b"]`) | Models run |
|---|---|
| `false` (default) | `llama3.1-8b`, `qwen3-8b` |
| `"alt2"` | `llama3.1-8b_alt2`, `qwen3-8b_alt2` |
| `["base", "alt2"]` | base and alt2 of each model |
| `{"llama3.1-8b": "alt1"}` | `llama3.1-8b_alt1`, `qwen3-8b` |
| `{"qwen3-8b": ["base", "alt1"]}` | `llama3.1-8b`, `qwen3-8b`, `qwen3-8b_alt1` |
| `true` | base and every variant of each model |

An unknown variant, or a model in the dict that is not in `models`, is rejected before the run starts (HTTP 422 in the API).

## Consensus

The consensus step combines the models' votes (`<model>_consensus` columns) for each text.

Script: in `src/run_consensus.py` set `mode = "multiclass"`, `dataset_name`, `specific_date` (the run folder, or `"latest"` for the most recently modified one), `consensus_threshold` and `consensus_strategy`, and pass `results_dir="data/results"` to `ConsensusConfig`. Then run:

```bash
poetry run python -m src.run_consensus
```

API: `POST /consensus/` with a body like `src/api/experiments/consensus/final_experiments/02_books.json`.

Prefer an explicit date to `"latest"`, since any newer folder of the same dataset would be picked.

For each text:
- `consensus_score` is the share of the most common vote;
- `is_problematic` marks a tie between the two most common votes, such as three different votes;
- `resolved_annotation` is the majority label.

Below `consensus_threshold`, the strategy decides: `majority_vote`, `weighted_vote`, `unanimous_only` or `remove_outliers` (settings in `src/config/conflict_resolution.py`). A `-1` counts as a vote here; later steps drop texts with invalid votes.

Outputs, in the run folder:
- `consensus/dataset_consenso.csv`: the annotations plus the consensus columns, without the problematic texts. This file feeds fine-tuning and human validation.
- `consensus/pairwise_agreement.csv` and `consensus/cohens_kappa.csv`; Fleiss' κ is reported in `summary/sumario_experimento.json`.
- `consensus/problematic_cases.csv`: texts with consensus score below 0.6. Fine-tuning removes these.
- `summary/alta_confianca.csv` and `summary/necessita_revisao.csv`: texts at or above and below the threshold.

### Vote patterns

With three models, a text is:
- **invalid** if any vote is `-1`;
- **all distinct** if the three valid votes differ;
- **unanimous** (3x0) if all agree;
- **split** (2x1) otherwise.

In a split vote, two models choose the majority label M and the dissenting model d chooses label m.

## Two-phase annotation

Two-phase annotation narrows the class list before asking the LLMs (`src/systems/class_filter_system/`). It runs per outer cross-validation fold:

1. The training fold is de-duplicated by `text_id` and split into `n_inner_folds` parts; part `holdout_fold_index` is held out.
2. **Phase 1:** a TF-IDF + logistic regression classifier, trained on the other parts, ranks the classes of each held-out text. Recall@k is measured over `k_sweep`.
3. **Phase 2:** the LLMs annotate the held-out texts zero-shot, seeing only the top `k` candidate classes in ascending code order, so the ranking is not revealed. An answer outside the candidates is invalid.
4. With `run_baseline`, the same texts are also annotated with all classes.

Enable it with a `class_filter` block in the experiment file:

```json
"class_filter": {"enabled": true, "method": "logistic_regression", "k": 3, "k_sweep": [2, 3, 4],
                 "n_inner_folds": 5, "holdout_fold_index": 0, "run_baseline": false, "resume_from": null}
```

Run it with `src/run_two_phase_annotation.py` (set `experiment`), or through `POST /annotation/`, which detects the block. Few-shot prompts are not supported.

Outputs go to `<results.dir>/<dataset>/two_phase/<timestamp>/`:
- per fold: `fold_N/recall_at_k.csv`, `fold_N/filter_report.json`, `fold_N/filtered/annotations.csv` and the optional `fold_N/baseline/`;
- at the root: `recall_at_k_all_folds.csv`, `recall_at_k_aggregated.csv`, `config.json` and `_checkpoints/`.

To resume a run, set `class_filter.resume_from` to its timestamp.

Related scripts:
- `scripts/run_consensus_two_phase.py` runs the consensus per fold;
- `scripts/compare_filtered_vs_baseline.py` compares the filtered and baseline annotations on the same texts;
- `scripts/recompute_recall.py` recomputes recall@k for an old run.

Defaults are in `src/config/class_filter.py`.

## Binary annotation

Binary annotation asks each model **yes or no for each class**, with one prompt per class, instead of asking for the text's class. With 23 classes and 3 models, each text gets 23 × 3 = 69 questions. A text can get several "yes" answers, so the result is a set of labels, not a single one. It was added for a multi-label content-rating task and is not used in the paper.

Code: `src/systems/llm_annotation_system/binary_annotation/`, plus `pipeline_binary.py` and `consensus/pipeline_binary.py` in the same package. There are two steps, always in this order:

| Step | What it does | Script | API |
|---|---|---|---|
| 1. Annotation | asks every model yes or no for every class | `mode = "binary"` in `src/run_annotation.py` | `POST /binary-annotation/` |
| 2. Consensus | combines the models' answers for each text × class pair | `mode = "binary"` in `src/run_consensus.py` | `POST /binary-annotation/consensus` |

### Preparing a dataset

Binary annotation reads the same local datasets as multiclass annotation (see [Datasets](DATASETS.md#local-or-private-datasets)); `label_column` can be `null`. It also needs one prompt per class, by default in `data/datasets/<dataset>/class_prompts.json`. Another file name or path goes in `class_prompts_file`, and the prompts can also be given directly in the experiment, under `class_prompts`.

Every class in `label_meanings` needs a prompt. The key is the class code (`"0"`) or its name. Each class takes one of two forms:

```jsonc
{
    // 1) Description and examples, filled into the default template (BINARY_CLASS_PROMPT)
    "0": {
        "description": "Description of the label...",
        "examples": [
            "A situation that illustrates the label.",              // free text → "- <text>"
            {"text": "example message", "answer": "SIM"}            // → "- Mensagem: ... → Resposta: SIM"
        ]
    },
    // 2) The class's complete prompt, with {text} where the message goes
    "2": "... <mensagem>{text}</mensagem> ... Responda {\"resposta\": \"SIM\"} ou {\"resposta\": \"NAO\"}"
}
```

- The default template is `BINARY_CLASS_PROMPT` in `src/config/prompts.py`, written in Portuguese for a content-rating task. Its placeholders are `{text}`, `{description}` (the manifest's `prompt` field), `{class_name}` (the name in `label_meanings`), `{class_description}` and `{examples}` (one example per line).
- `custom_prompt` in the experiment replaces that template. It can use `{text}`, `{class_name}`, `{class_code}`, `{class_description}`, `{examples}`, `{description}` and `{description_lower}`. An unknown placeholder, such as `{message}`, stops the run with an error; other braces, such as a JSON output format, stay as text.
- `answer` in the examples can be `SIM`/`NAO`, `sim`/`não` or `yes`/`no`, and enters the prompt as written.
- The longest prompt plus the answer must fit in Ollama's context window (`OLLAMA_CONTEXT_LENGTH`). Long descriptions or many examples can exceed it.

The example dataset `data/datasets/exemplo_tickets/` has a `class_prompts.json`.

### Experiment file

Binary experiments live in `src/api/experiments/binary_annotation/`. The same JSON is the body of `POST /binary-annotation/`; the schema is `BinaryAnnotationRequest` (`src/api/schemas/binary_annotation_experiment/`).

```json
{
  "dataset_name": "exemplo_tickets",
  "dataset_config": {"sample_size": 10, "random_state": 42, "remove_texts": true},
  "models": ["qwen3-8b", "mistral-7b", "deepseek-r1-8b"],
  "keep_columns": [],
  "class_prompts_file": "class_prompts.json",
  "custom_prompt": null,
  "annotation": {
    "use_alternative_params": false,
    "model_strategy": "parallel",
    "class_strategy": "parallel",
    "max_concurrent_classes": 10,
    "keep_alive": "24h"
  },
  "cache": {"dir": "data/.cache"},
  "results": {"intermediate": 100, "dir": "data/results"}
}
```

| Key | Meaning |
|---|---|
| `dataset_name`, `dataset_config`, `models` | as in [multiclass annotation](#experiment-files) |
| `keep_columns` | dataset columns copied to the output spreadsheets, e.g. `["message_id"]`; a missing column only logs a warning |
| `class_prompts_file`, `class_prompts` | where the class prompts come from; see [Preparing a dataset](#preparing-a-dataset) |
| `custom_prompt` | replaces the default template |
| `annotation.class_strategy` | a text's classes asked in `parallel` or `sequential` (instead of `rep_strategy`) |
| `annotation.max_concurrent_classes` | questions in flight per model; texts go one at a time |
| `annotation.use_alternative_params`, `model_strategy`, `keep_alive` | as in multiclass annotation |
| `cache.dir` | only for Hugging Face downloads; there is no response cache |
| `results.dir`, `results.intermediate` | root of the results and checkpoint interval, in texts |

There are no repetitions per model: each model answers each question once.

Keep `max_concurrent_classes` at or below Ollama's `OLLAMA_NUM_PARALLEL`, and keep it fixed for a whole run, because each answer's latency (`annotation_time_sec`) depends on it. Once the GPU is saturated, a higher value barely changes the speed.

### Models and thinking

The thinking mode of Qwen3 and DeepSeek-R1 is turned off in binary annotation through `binary_params` in `src/config/llms.py`, so they answer directly. Mistral has no thinking mode. Use Ollama 0.17.1: newer versions ignore the request to turn thinking off for DeepSeek-R1, which keeps reasoning hidden and becomes much slower (see [Deployment](DEPLOYMENT.md#ollama-version)).

### Running and monitoring

Script: in `src/run_annotation.py` set `mode = "binary"`, `run_type` and `experiment` (a file name in `src/api/experiments/binary_annotation/`, without `.json`), then run `poetry run python -m src.run_annotation`.

API: `POST /binary-annotation/` with the experiment as body returns an `annotation_id`. The job enters the same queue as the other GPU jobs, so it starts as `queued` and becomes `running` when the worker takes it. Binary jobs share the annotation registry:

- `GET /annotation/{annotation_id}`: status, progress and message;
- `POST /annotation/{annotation_id}/cancel`: cancels it, queued or running; the answers already given stay in the checkpoint;
- `GET /queue/`: the running job, the queued ones and whether the worker is alive.

The worker log starts with `Total de perguntas … | Já no checkpoint … | A fazer …` and then shows a progress bar, `Anotando (binário)`, with the remaining time.

### Resuming and starting over

Answers are saved to `<results.dir>/<dataset>/binary/intermediate.csv`, one row per text, class and model. Like the multiclass checkpoint, it is **per dataset, not per run**.

- **Resume:** submit the same experiment again. Only the missing questions are asked; the log shows how many were already in the checkpoint. With `remove_texts: true`, texts already in the checkpoint are dropped before annotation, but the output spreadsheets still have every row of the dataset. With `false`, the checkpoint still skips the questions already answered, so adding a model asks only that model.
- **Start over:** move `intermediate.csv` away before submitting. Do it whenever something that changes the answers changes: models, prompts or the Ollama version.

### Reading the answers

`src/systems/llm_annotation_system/core/binary_response_processor.py` reads each answer as yes (`1`), no (`0`) or invalid (`-1`). Reasoning inside `<think>`, `<thinking>` or `<reasoning>` is ignored, even without the opening tag or when cut off.

1. **An answer field,** with or without JSON, markdown or surrounding text: `{"resposta": "SIM"}`, `{'resposta': 'nao'}`, `{"resposta": true}`, `Resposta: SIM`, `**Resposta final:** NÃO`, `A resposta é SIM`, `{"answer": "yes"}`. Without `resposta` or `answer`, fields such as `rotulo`, `decisão` or `label` count only if their value is yes or no. Conflicting values in the same answer, such as `"SIM" ou "NAO"`, give `-1`.
2. **Without a field,** only a short, isolated answer at the start: `SIM`, `**Não.**`, `Sim, ...`, `SIM - ...`.
3. **Anything else** is invalid, e.g. `talvez`, `N/A` or `Não há indícios...`. An invalid answer is better than a guessed one, since "no" and "não" appear often inside Portuguese sentences.

Accepted values, case-insensitive: `SIM`, `S`, `yes`, `true`, `verdadeiro`, `1` and `NÃO`, `NAO`, `N`, `no`, `false`, `falso`, `0`.

### Binary consensus

Once the annotation is complete, run the consensus. The body is that of `POST /consensus/` without `categories`:

```json
{
  "dataset_name": "exemplo_tickets",
  "results_dir": "data/results",
  "specific_date": "2026-10-22_16-35-47",
  "consensus_threshold": 0.8,
  "consensus_strategy": "majority_vote"
}
```

- `specific_date` is the run folder inside `<results_dir>/<dataset>/binary/`. Prefer it to `"latest"`, which picks the most recently modified folder.
- Always set `results_dir`, because the schema default is machine-specific.
- Status at `GET /consensus/{job_id}`. Consensus jobs run outside the queue.

The multiclass consensus runs unchanged, with each text × class pair as one item (its `text_id` in `annotations.csv` is `<text_id>:<class>`). With three models and the defaults, the majority answer wins. When the models tie, for example when one says yes, one says no and one is invalid, the first answer is kept and the item is marked problematic. With ground truth, an item's label is `1` when the class is the text's true class, and the consensus is validated against that.

### Binary outputs

```
<results.dir>/<dataset>/binary/
├── intermediate.csv               ← the dataset's checkpoint: one row per (text, class, model)
└── <YYYY-MM-DD_HH-MM-SS>/
    ├── binary_labels_<model>.csv  ← annotation: one per model, one column per class
    ├── annotations.csv            ← annotation: one item per (text, class), the consensus input
    ├── prompts.json               ← annotation: the prompt used for each class
    ├── class_metrics.csv          ← annotation, with ground truth only: precision, recall and F1 per class and model
    ├── binary_labels.csv          ← consensus: one column per class with the resolved answer
    ├── consensus/                 ← consensus: the multiclass consensus artifacts
    └── summary/                   ← consensus: alta_confianca.csv, necessita_revisao.csv, sumario_experimento.json
```

- In the spreadsheets, `1` = yes, `0` = no and `-1` = invalid.
- The `binary_labels*.csv` files have one row per row of the loaded dataset, with the `keep_columns` first. Repeated texts are annotated once and repeat the same answers on each row.
- Without ground truth, the metrics are skipped and everything else is the same.

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| HTTP 503 `Redis indisponível` | Redis is not running | start Redis; see [API](API.md#starting-the-server) |
| The job stays `queued` and the message says no worker is running | the worker is not running | start `poetry run python -m src.api.worker` |
| DeepSeek-R1 takes 10 s or more per question, or answers nonsense | an Ollama version that ignores `think=false` | check that `ollama --version` is 0.17.1 |
| A model is missing from `ollama ps` | not enough GPU memory, so Ollama unloaded it | lower `OLLAMA_NUM_PARALLEL` or the context length |
| Many `-1` answers | the model answered outside the expected format | look for `Resposta sem sim/não reconhecível` warnings in the log |

To count invalid answers per model:

```bash
poetry run python -c "
import pandas as pd
df = pd.read_csv('data/results/<dataset>/binary/intermediate.csv')
print(df.groupby('model')['answer'].apply(lambda s: f'{(s == -1).sum()} invalid of {len(s)}'))"
```

## Derived datasets

- **Perspectivism** (`src/run_perspectivism.py`): one row per model vote (`text_id, text, label, llm, label_description`), without invalid votes. Written to `perspectivismo/dataset_perspectivismo.csv`.
- **Vote distributions** (`soft_labels/soft_label_dataset_builder.py`): for each text, the normalized distribution of valid votes, e.g. 2/3 and 1/3 for a split vote.
- **Control targets** (`soft_labels/control_target_builder.py`): label smoothing, a random minority and a permuted minority.

The vote distributions and control targets are built on the fly by fine-tuning; see [Fine-tuning](FINE_TUNING.md#training-targets).

## Instance selection (BiO-IS)

`src/run_instance_selection.py` applies BiO-IS to the consensus labels. BiO-IS trains a calibrated logistic regression out of fold, then removes redundant instances (correct with high confidence, at rate `beta`) and likely noisy ones (wrong with low entropy, at rate `theta`).

- `mode = "single"` runs one setting.
- `mode = "sweep"` runs several values of one parameter.

Outputs go to `instance_selection/<method>_<params>_seed<N>/`: `dataset_filtrado.csv`, `instancias_removidas.csv` and `instance_selection_report.json`. A sweep also writes `sweep_<param>.csv`. Defaults are in `src/config/instance_selection.py`. Fine-tuning can apply the same selection; see [Fine-tuning](FINE_TUNING.md#instance-selection).
