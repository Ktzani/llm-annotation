# Fine-tuning

The fine-tuning pipeline trains a student classifier (RoBERTa-base by default) on LLM annotations with cross-validation on the dataset's folds, and evaluates it on the benchmark labels of each held-out fold. The training target can be the majority label, the distribution of votes or one of several controls.

Code: `src/systems/fine_tune_system/`. Entry point: `src/run_fine_tunning.py`. Schemas: `src/api/schemas/fine_tuning/`.

## Contents

- [Running](#running)
- [Experiment files](#experiment-files)
- [Training targets](#training-targets)
- [What the pipeline does](#what-the-pipeline-does)
- [Outputs](#outputs)
- [Instance selection](#instance-selection)
- [Evaluation and comparison modules](#evaluation-and-comparison-modules)
- [Statistics](#statistics)

## Running

Fine-tuning needs CUDA; cross-validation refuses to start without it.

Script: set `job` in `src/run_fine_tunning.py` to a file under `src/api/experiments/fine_tuning/`, without `.json`, then run:

```python
job = "final_experiments/02_books_regime_soft_labels_seed43"
```

```bash
poetry run python -m src.run_fine_tunning
```

API: `POST /fine-tuning/` with the same JSON. The job enters the same queue as the annotations and waits for any job ahead of it, since jobs run one at a time (see [API](API.md#job-queue)). Before it starts, the worker unloads any Ollama models from GPU memory. Training runs in a child process of the worker, and `POST /fine-tuning/{id}/cancel` kills it and frees the GPU.

## Experiment files

```json
{
  "dataset": {
    "dataset_name": "books",
    "cache_dir": "data/.cache",
    "results_dir": "data/results",
    "specific_date": "2026-09-13_07-19-54"
  },
  "model_name": "roberta-base",
  "run_type": "cross-validation",
  "training_mode": "soft_labels",
  "hyperparams": {
    "learning_rate": 5e-05, "num_epochs": 20, "train_batch_size": 64, "eval_batch_size": 128,
    "weight_decay": 0.01, "max_length": 256, "seed": 43
  },
  "instance_selection": {"enabled": false},
  "max_parallel_folds": 5,
  "run_name": "roberta-base_regime-soft-labels_seed43"
}
```

| Key | Meaning |
|---|---|
| `dataset.specific_date` | annotation run folder whose consensus is used; `"latest"` takes the most recently modified one, so pin the date |
| `model_name` | any Hugging Face sequence-classification checkpoint |
| `run_type` | `cross-validation` (all folds) or `single` (a quick test) |
| `training_mode` | the training target; see below |
| `hyperparams` | learning rate, epochs, batch sizes, weight decay, max length, seed |
| `instance_selection` | optional BiO-IS before training. **Enabled by default in the schema**: set `"enabled": false` unless you want it |
| `max_parallel_folds` | folds trained at once, as separate processes on the same GPU |
| `run_name` | output folder name |
| `resume_from` | an existing run folder to resume from its last checkpoints |
| `export_dir` | optional folder where each finished run is copied without its weights (`final_model/` and checkpoints), keeping `<dataset>/<date>/finetuning/vN_<run_name>/`; with `RESULTS_REMOTE` set, the copy is also sent there with rclone (see [Deployment](DEPLOYMENT.md#moving-data-to-and-from-a-server)) |

Schema defaults: learning rate 5e-5, 20 epochs, batch sizes 32 and 64, weight decay 0.01, max length 256, seed 42, 4 parallel folds. The paper uses batch sizes 64 and 128 and 5 parallel folds.

## Training targets

| `training_mode` | Paper name | Target for each training text |
|---|---|---|
| `aggregated` | Majority | the majority label (`resolved_annotation`) |
| `soft_labels` | Votes | the distribution of valid votes, e.g. 2/3 and 1/3 for a split vote |
| `label_smoothing` | Smooth | split votes: 2/3 on the majority, the remaining 1/3 spread evenly over the other classes |
| `shuffled_minority` | Random | split votes: the 1/3 goes to a random class other than the majority, drawn per text |
| `permuted_minority` | Permuted | split votes: the dissenting labels are permuted among the training texts of the same block (same majority label and same dissenting model), within each fold |
| `restricted_permuted_minority` | Restricted | the Permuted shuffle, only among the split votes whose majority label is the text's benchmark label; every other text keeps its votes. The only target that reads the benchmark labels of training texts |
| `aggregated_replicated` | not in the paper | the majority label repeated three times, to match the size of `perspectivism` |
| `perspectivism` | not in the paper | one training row per model vote |

- Unanimous texts keep a one-hot target in every mode.
- Soft targets are trained with cross-entropy against the target distribution (`SoftLabelTrainer`). Hard targets use the standard Hugging Face loss.
- The random draws are seeded by the run seed: Random by text, Permuted and Restricted by fold and block. Their mappings are saved in the run folder (`shuffled_minority_mapping.csv`, `permuted_minority_mapping/fold_k.csv`, `restricted_permuted_minority_mapping/fold_k.csv`).

The builders are in `src/systems/llm_annotation_system/soft_labels/`.

## What the pipeline does

`FineTuningPipeline.run()` (`pipeline.py`):

1. Loads `consensus/dataset_consenso.csv` from the annotation run, computing it if missing.
2. Removes texts with any invalid vote, the texts in `consensus/problematic_cases.csv` and, for Majority, texts with an invalid majority. In the paper this leaves 32,617 training-eligible texts in Books and 36,868 in DBLP.
3. Loads the folds (`train_fold_k`, `test_fold_k`) until one is missing.
4. Optionally applies instance selection and checks that the disk has room for the training peak (30 GiB, minus what a resumed run already wrote).
5. For each fold:
   - the training set is the eligible annotated texts in the training fold, with LLM-derived targets;
   - the test set is the full test fold with **benchmark labels**, including texts with invalid or all-distinct votes;
   - every test text whose `text_id` also appears in the training set is removed;
   - the model is trained for `num_epochs` epochs and the last epoch's model is evaluated on the test set.
6. Computes metrics by agreement stratum, saves the results and deletes the checkpoints' weights; each fold's final weights stay in `final_model/`.

Within a fold and seed, all targets share the starting checkpoint, documents and hyperparameters. The seed is set before the model is created (initialization of the classification head), is the Trainer seed (data order and dropout) and sets the random draws of Random, Permuted and Restricted. Each fold records the hash of its initial classification head in `init_head_sha256.txt`. The folds are fixed by the dataset.

## Outputs

`<results_dir>/<dataset>/<date>/finetuning/v<N>_<run_name>/`, where N grows with each run of the same annotation, e.g. `v14_roberta-base_regime-soft-labels_seed43`:

- `config.json`: the full request.
- `training_data_summary.json`: annotated and kept texts.
- `<model>[_<training_mode>]_fine_tuning_results.json`:
  - per fold, the test set's `eval_accuracy`, `eval_f1_macro`, `eval_ece`, `eval_brier` and `eval_loss`;
  - `cv`, with mean and standard deviation;
  - `calibration_by_agreement`.
- `calibration_by_agreement.json`: macro-F1, accuracy, ECE and Brier per fold for the strata `3x0`, `2x1`, `1x1x1` and `voto_invalido`.
- `<model>/fold_<k>/predictions.csv`: one row per test text, with `text_id`, `label` (benchmark label), `prob_0` … `prob_{K-1}` and `logit_0` … `logit_{K-1}`.
- `<model>/fold_<k>/final_model/`: the final weights.
- `<model>/fold_<k>/trainer_state.json`: the training log.
- `<model>/fold_<k>/train_targets.csv`: the training target of each row (`text_id`, `target`).
- `<model>/fold_<k>/init_head_sha256.txt`: hash of the classification head at initialization.
- `pipeline.log`: the run log.
- The Random, Permuted and Restricted mappings, when applicable.

Without `run_name`, the folder is named `<model>_<training_mode>[_<selection method>][_single]`.

## Instance selection

With `instance_selection.enabled`, BiO-IS filters each training fold before training (see [Annotation](ANNOTATION.md#instance-selection-bio-is)). `instance_selection.sweep` (`{"param": "beta", "values": [...]}`) trains one model per value and writes `curve.csv`.

## Evaluation and comparison modules

`src/systems/fine_tune_system/evaluation/`:

| Module | Purpose |
|---|---|
| `regime_comparison.py` | finds the runs of each target for a dataset and seed (`locate_runs`: highest `vN` per target, seed read from `config.json`) and compares them paired by fold |
| `paired_comparator.py` | paired statistics (see below) |
| `seed_contrasts.py` | target contrasts per seed and fold, consolidated by averaging seeds within each fold |
| `split_vote_outcomes.py` | top-1, top-2 and probabilities on split-vote test texts, grouped by whether the benchmark label is the majority, the dissenting label or neither |
| `dissent_ranking.py` | the within-block pairing test: AUROC of log p(c) − log p(c′) between texts whose dissenting labels differ, within blocks of the same majority label and dissenting model |
| `top2_interaction.py` | exploratory top-2 interaction between groups |
| `disagreement_structure.py` | majority, minority, dissenting model and stratum of each text |
| `supervision_comparison.py` | benchmark labels versus LLM labels, with and without BiO-IS |

`src/systems/fine_tune_system/training/calibration.py` defines ECE (15 equal-width bins on the top probability) and the multiclass Brier score.

## Statistics

The test fold is the unit of analysis.

- **Paired difference:** targets are compared on the same test texts within each seed and fold. Seeds are averaged within fold, and the ten fold differences are the sample.
- **Corrected t test:** the standard error uses the Nadeau–Bengio correction for overlapping training sets, s·√(1/10 + 1/9), with nine degrees of freedom (`PairedSystemComparator.corrected_diff`).
- **Multiplicity:** Bonferroni and Benjamini–Hochberg are available in `PairedSystemComparator`. The paper applies Holm to its six planned tests and Bonferroni-adjusted intervals across the two collections for exploratory contrasts; both are computed in `src/notebooks/mq/resultados_acl.ipynb`.
