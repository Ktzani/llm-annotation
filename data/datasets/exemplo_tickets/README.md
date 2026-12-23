# Example local dataset: `exemplo_tickets`

30 support tickets in Portuguese (10 per class), labeled **financeiro** (billing), **suporte técnico** (technical support) and **comercial** (sales). It is a template for registering a proprietary dataset, or any dataset that is not on the Hugging Face Hub.

## Folder layout

```
data/datasets/exemplo_tickets/     ← the folder name becomes the dataset_name
├── dataset.json                   ← manifest: says how to read the files
├── data.csv                       ← all texts (what annotation uses)
├── class_prompts.json             ← one prompt per class, for binary annotation (optional)
├── train_fold_0.csv / test_fold_0.csv   ← folds (fine-tuning and two-phase annotation only)
└── train_fold_1.csv / test_fold_1.csv
```

Every folder in `data/datasets/` with a `dataset.json` is registered automatically. No code change or API restart is needed.

## The manifest (`dataset.json`)

```jsonc
{
    "path": "data.csv",                  // main file (relative to this folder)
    "text_column": "texto",              // column with the text to classify
    "label_column": "classe",            // column with the true label; null if there is none
    "label_meanings": {                  // code → name of each class
        "0": "financeiro",
        "1": "suporte técnico",
        "2": "comercial"
    },
    "prompt": "Support ticket",          // how the text is called in the prompt
    "description": "...",                // free text, documentation only
    "read_kwargs": {"sep": ";"}          // pandas.read_csv options (here: ; separator)
}
```

(JSON does not allow `//` comments; they are here only to explain.)

- **`label_meanings`** is what the LLM sees in the prompt; it answers with the code:
  ```
  - 0: financeiro
  - 1: suporte técnico
  - 2: comercial
  ```
- **Label column:** it may hold the class **name** (as in this example, case-insensitive) or the **code** (`0`, `1`, `2`). Both are converted to the code. A value outside `label_meanings` makes loading fail and lists those values.
- **No ground truth?** Use `"label_column": null`. The valid classes come from `label_meanings` and accuracy metrics are skipped.
- **CSV exported from Excel** with broken accents: `"read_kwargs": {"sep": ";", "encoding": "latin-1"}`.
- Accepted formats: `.csv`, `.tsv`, `.parquet`, `.json`, `.jsonl`, `.xlsx`, `.xls`.

## Running the annotation

The ready-made experiments are in `src/api/experiments/annotation/general_dataset/` (`basico.json`, `completo.json`, `few_shot.json`, `custom_prompt.json`). The only field that differs from a Hugging Face dataset is `"dataset_name": "exemplo_tickets"`.

**Script:** in `src/run_annotation.py`, set
```python
run_type = "dataset"
experiment = "general_dataset/basico"
```
and run `poetry run python -m src.run_annotation`.

**API:** `POST /annotation/` with the JSON content as body. In Docker, change `cache.dir` and `results.dir` to `/app/data/.cache` and `/app/data/results`; the dataset is already at `/app/data/datasets` through the mounted volume.

Results are written to `data/results/exemplo_tickets/<date>/annotations.csv`, with metrics against the `classe` column.

For binary annotation (one yes/no question per class), see `src/api/experiments/binary_annotation/exemplo_tickets.json`, which uses `class_prompts.json`.

## Fine-tuning and two-phase annotation

These flows look for `train_fold_{k}` and `test_fold_{k}` in the folder. Folds are discovered in sequence (0, 1, ...) until one is missing. This example has 2 stratified folds: each `test_fold` has 5 texts per class, and the `train_fold` with the same k has the other 15.

- The fold texts must be **identical** to those in `data.csv`, because they are aligned by the text hash.
- If the experiment asks for `train_fold_0.parquet`, the folder may have `train_fold_0.csv`: the same name with any accepted extension works.
- Without folds, annotation works normally, but fine-tuning has nothing to train on.

After annotating, use `"dataset_name": "exemplo_tickets"` in the fine-tuning JSON (see `src/api/experiments/fine_tuning/local_job.json`).

## Registering your own dataset

1. Copy this folder under another name, e.g. `data/datasets/my_contracts/`.
2. Add your files and adjust `text_column`, `label_column`, `label_meanings` and `prompt`.
3. Check that it was recognized:
   ```python
   from src.utils.data_loader import load_hf_dataset
   from src.api.schemas.annotation_experiment.dataset import DatasetConfig
   texts, categories, gt = load_hf_dataset("my_contracts", "data/.cache", DatasetConfig())
   ```
   or call `GET /datasets/` on the API.
4. Use `"sample_size": 10` in the experiment for a quick first test.

The `data/` folder is in `.gitignore`, so proprietary data does not go into the repository. The only exception is this example, allowed in `.gitignore`. New datasets in `data/datasets/` are ignored automatically.
