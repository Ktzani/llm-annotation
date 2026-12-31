# Reproducing the paper

The paper asks what a classifier can learn from the vote that majority voting discards. Three LLMs vote on every document of three collections. Readers audit a sample of the votes. RoBERTa students are trained on the majority label, on the vote distribution and on controls.

This guide maps each part of the paper to the configuration files and commands in this repository.

| Step | Collections | Needs a GPU | Guide |
|---|---|---|---|
| 1. Annotate with three LLMs | Books, DBLP, AGNews | yes | [Annotation](ANNOTATION.md) |
| 2. Consensus and vote patterns | Books, DBLP, AGNews | no | [Annotation](ANNOTATION.md#consensus) |
| 3. Human audit | Books, DBLP | no | [Human validation](HUMAN_VALIDATION.md) |
| 4. Train students | Books, DBLP | yes | [Fine-tuning](FINE_TUNING.md) |
| 5. Analyses and tests | Books, DBLP (AGNews for votes only) | no | below |

## Setup

1. Install the project ([Getting started](GETTING_STARTED.md)).
2. Install **Ollama 0.17.1** and start it with the paper's server settings ([Deployment](DEPLOYMENT.md#ollama-server-settings)).
3. The collections and their ten folds come from the Hugging Face Hub: `waashk/books`, `waashk/dblp` and `waashk/agnews`.

The experiment files in `src/api/experiments/*/final_experiments/` use `data/results` and `data/.cache`, relative to the repository root. Inside Docker they point to the mounted `/app/data`, because the working directory is `/app`.

## 1. Annotation

Each document is annotated once by each model, zero-shot, with the `simpler` prompt and the full class list:
- models `qwen3-8b`, `deepseek-r1-8b` and `llama3.1-8b`, with Ollama's default decoding;
- 15 concurrent documents per model (`max_concurrent_texts: 15`);
- invalid answers coded as `-1`.

| Collection | Experiment file |
|---|---|
| Books | `src/api/experiments/annotation/final_experiments/02_books.json` |
| DBLP | `src/api/experiments/annotation/final_experiments/03_dblp.json` |
| AGNews | `src/api/experiments/annotation/final_experiments/09_agnews.json` |

Run each with `src/run_annotation.py` (`run_type = "dataset"`) or `POST /annotation/`. Each run creates `data/results/<collection>/<timestamp>/annotations.csv`. Move any old `data/results/<collection>/intermediate.csv` away first ([why](ANNOTATION.md#checkpoints-and-resuming)).

The `smoke` files in the same folder annotate 300 documents and are useful to check the setup.

## 2. Consensus and vote patterns

Run the consensus on each annotation run, with threshold 0.8 and `majority_vote`. Use the bodies in `src/api/experiments/consensus/final_experiments/`, with `specific_date` set to your run's timestamp:

```bash
curl -X POST http://localhost:8000/consensus/ -H "Content-Type: application/json" \
     -d @src/api/experiments/consensus/final_experiments/02_books.json
```

This writes `consensus/dataset_consenso.csv`, which feeds fine-tuning and the human audit. Accuracy and macro-F1 of each model are already in the annotation run's `model_metrics.csv`.

Vote patterns (see [vote patterns](ANNOTATION.md#vote-patterns)) expected with the paper's annotations:

| Collection | Classes | Annotated | Invalid | All distinct | Unanimous | Split |
|---|---|---|---|---|---|---|
| Books | 8 | 33,594 | 211 | 766 | 23,007 | 9,610 |
| DBLP | 10 | 38,053 | 161 | 1,024 | 25,823 | 11,045 |
| AGNews | 4 | 127,600 | 283 | 318 | 114,596 | 12,403 |

LLM sampling is not deterministic, so a new annotation run gives close but not identical counts.

## 3. Human audit

Three readers per collection judged samples of groups A, B and C in rounds, with the web app in `src/systems/human_validation_system/`. The protocol, the outcome rules and the estimator are in [Human validation](HUMAN_VALIDATION.md).

- Books used rounds 1–7 and DBLP rounds 1–10. Besides the margin of error, each audit ended after ten complete rounds or on 20 December 2026, whichever came first. The app does not enforce this cap.
- The sample is a deterministic function of the seed and the consensus file. Running the app on the same `dataset_consenso.csv` draws the same documents in the same order.
- The judgments themselves cannot be regenerated. Given the consolidated workbook, the estimates are recomputed by the app's **Recalcular métricas** action. `src/notebooks/mq/validacao_apoio_pareado.ipynb` computes the paired support analysis.

## 4. Students

RoBERTa-base is fine-tuned with ten-fold cross-validation, training on nine folds and testing on the tenth:
- 20 epochs, learning rate 5e-5, weight decay 0.01;
- maximum length 256 tokens;
- batch sizes 64 (training) and 128 (evaluation).

The model after the 20th epoch is evaluated once on the test fold, with no checkpoint selection. The test fold keeps every document with its benchmark label, except texts that also appear in the training fold.

Each run is one file in `src/api/experiments/fine_tuning/final_experiments/`. Seed-42 files have no seed suffix; the others end in `_seed43` or `_seed44`.

| Target | `training_mode` | Seeds | Books files | DBLP files |
|---|---|---|---|---|
| Majority | `aggregated` | 42, 43, 44 | `02_books_regime_majoritario*.json` | `03_dblp_regime_majoritario*.json` |
| Votes | `soft_labels` | 42, 43, 44 | `02_books_regime_soft_labels*.json` | `03_dblp_regime_soft_labels*.json` |
| Permuted | `permuted_minority` | 42, 43, 44 | `02_books_regime_minoria_permutada*.json` | `03_dblp_regime_minoria_permutada*.json` |
| Smooth | `label_smoothing` | 42 | `02_books_regime_label_smoothing.json` | `03_dblp_regime_label_smoothing.json` |
| Random | `shuffled_minority` | 42 | `02_books_regime_minoria_embaralhada.json` | `03_dblp_regime_minoria_embaralhada.json` |
| Restricted | `restricted_permuted_minority` | 42, 43, 44 | `02_books_regime_minoria_restrita*.json` | `03_dblp_regime_minoria_restrita*.json` |

That is 28 runs of ten folds each: 22 for the five targets derived from votes alone and 6 for Restricted, which also reads the benchmark labels of the training texts.
- Set `dataset.specific_date` in each file to your annotation run, because the files pin the paper's dates.
- `export_dir` copies each finished run without its weights to `data/results_corrected`. Remove it if you do not need the copy.
- Other files in the folder (the AGNews and Movie Review runs, `sem_is`, `bio_is`, `curva_bio_is`, `perspectivismo`, `regime_perspectivista`, `regime_majoritario_x3` and the `_retomada` files) belong to earlier experiments, not to this paper.

Each run writes `predictions.csv` per fold with the probabilities of every class. All the paper's student results are computed from these files.

## 5. Analyses and tests

`src/notebooks/mq/resultados_acl.ipynb` recomputes every result table from the saved runs, on CPU, in a few minutes:
- the votes and consensus files;
- the DBLP folds on the Hugging Face Hub, for the overlap exclusion;
- the fold predictions;
- the Permuted mappings;
- the human validation workbooks and ledgers.

Set the folders at the top: `RESULTS_DIR` for the fine-tuning runs, `VOTES_DIR` for the annotation runs of the three collections and `HV_DIR` for the human validation data. In a fresh reproduction, `RESULTS_DIR` and `VOTES_DIR` are both `data/results`. The notebook writes its CSV files to `<RESULTS_DIR>/mq/resultados_acl/`. Each section names the paper tables it reproduces. Section 18 lists every student number quoted in the paper, in the paper's format (`numeros_artigo.csv`). The last cell compares the tables with a reference copy when one is available.

The analyses use the test fold as the unit: contrasts are averaged over seeds within each fold, and the standard error uses the Nadeau–Bengio correction (see [Statistics](FINE_TUNING.md#statistics)).

| Paper | What is computed | Code |
|---|---|---|
| Documents, votes and students (Table 1); Appendix A (Table 9, DBLP overlap) | vote patterns, eligible and tested texts, agreement of each annotator, DBLP overlap exclusion | notebook Sections 1–2; leakage removal in `training/splits_aligner.py` |
| When the majority misses a label (Tables 2–4) | match rate under two shuffles, match rates by dissenting model, the DeepSeek rule, reader support | notebook Sections 3–4 and 15; `scripts/minority_vote_diagnostic.py`; `evaluation/disagreement_structure.py`; `src/systems/human_validation_system/` |
| Matching dissenting labels to texts (Tables 6–7) | pairing AUROC within blocks, coverage, excess choice, the six planned tests | notebook Sections 6–7, 10–11 and 13; `evaluation/dissent_ranking.py` |
| Changes in classification | top-1, top-2 entries and exits, macro-F1, ECE and Brier by stratum | notebook Sections 5, 9 and 11; `evaluation/split_vote_outcomes.py`, `training/calibration_by_agreement.py` |
| Appendices B–E | human audit, coverage, seeds, interaction, additional student results | notebook Sections 6, 9–10 and 12–15; `evaluation/paired_comparator.py`, `evaluation/seed_contrasts.py`, `evaluation/top2_interaction.py` |
| Offering a second label selectively (Appendix F) | coverage with a second label on the 10% of test records with the most probable second choice, per 1,000 records | notebook Section 16; `evaluation/second_label_budget.py` |
| Shuffling only where the majority is right (Appendix G, Tables 21–22; Restricted row of Table 6) | pairing AUROC of Restricted, its two planned tests with their own Holm adjustment, classification on the full test set, on the records of the pairing test and where all three models miss | notebook Section 17 |
| Numbers quoted in the text | every student number of Sections 5–6, the Discussion and Appendices C–G | notebook Section 18 |

Paths in the Code column are relative to `src/systems/fine_tune_system/` unless they start with `src/` or `scripts/`. The notebook calls these modules for each seed in `SEEDS`.

## Compute

- Annotation: one NVIDIA A100 80 GB serving the three models; an estimated 21, 25 and 56 GPU-hours for Books, DBLP and AGNews.
- Fine-tuning: between 15 h 38 min and 19 h 13 min per ten-fold run in Books and between 17 h 44 min and 21 h 34 min in DBLP, with five folds in parallel on one A100 80 GB; about 400 GPU-hours for the 22 runs. The six Restricted runs (60 fits, on three A100 80 GB) took about 104 more GPU-hours.
- Analyses and the human audit run on CPU.
