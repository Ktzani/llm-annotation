# Datasets

A dataset is referenced everywhere by its name (`dataset_name`): in annotation, consensus, two-phase annotation, fine-tuning and human validation. It can come from the Hugging Face Hub or from a local folder.

## Hugging Face datasets

Hub datasets are registered in `src/config/datasets_collected.py`, in two dictionaries.

`DATASETS` says where the data is and how to read it:

```python
DATASETS = {
    "books": {
        "path": "waashk/books",         # Hub repository
        "text_column": "text",
        "label_column": "label",        # None if there is no ground truth
        "categories": None,             # None = take the classes from LABEL_MEANINGS
        "description": "...",           # free text
        "prompt": "Book Review",        # how the text is called in the prompt
    },
}
```

`LABEL_MEANINGS` gives the class names, which are what the models see in the prompt:

```python
LABEL_MEANINGS = {
    "books": {"0": "children", "1": "graphic comics", ...},
}
```

The paper uses the Books, DBLP and AGNews collections of a public text classification benchmark (`waashk/books`, `waashk/dblp`, `waashk/agnews`). Each repository has the full data in `data.parquet` and ten cross-validation folds in `train_fold_{k}.parquet` and `test_fold_{k}.parquet`. Many other collections from the same benchmark are pre-registered.

Downloads are cached under `data/.cache/` (set `cache.dir` in the experiment).

### Choosing files and samples

The experiment file picks what to load, under `dataset_config`:

| Field | Meaning |
|---|---|
| `hf_file` | a single file in the repository, e.g. `"data.parquet"` (used in the paper) |
| `split` | a single split, e.g. `"train"` |
| `combine_splits` | several splits concatenated, e.g. `["train", "test"]` |
| `sample_size` | annotate only N texts (`null` = all) |
| `random_state` | seed for the sample |
| `remove_texts` | skip texts already in the dataset's checkpoint (see [Annotation](ANNOTATION.md#checkpoints-and-resuming)) |

Start with a small `sample_size` before annotating a full collection.

## Local or private datasets

Any folder `data/datasets/<name>/` with a `dataset.json` manifest is registered automatically, with no code change or API restart. The folder name is the `dataset_name`. `data/` is gitignored, so private data stays out of the repository; inside Docker it is mounted at `/app/data`. Set `LOCAL_DATASETS_DIR` to use another root folder.

```
data/datasets/
  tickets/
    dataset.json
    data.csv              # texts to annotate
    train_fold_0.csv      # optional: folds for fine-tuning and two-phase annotation
    test_fold_0.csv
```

`dataset.json`:

```json
{
  "path": "data.csv",
  "text_column": "text",
  "label_column": "label",
  "label_meanings": {"0": "billing", "1": "technical support", "2": "sales"},
  "prompt": "Support ticket",
  "description": "Internal support tickets",
  "read_kwargs": {"sep": ";"}
}
```

| Field | Required | Meaning |
|---|---|---|
| `text_column` | yes | column with the texts |
| `label_meanings` | yes | code → class name, shown in the prompt |
| `label_column` | no | ground-truth column; `null` to annotate from scratch |
| `path` | no | file or folder, relative to the manifest (default: the folder itself) |
| `prompt` | no | how the text is called in the prompt (default `"Text"`) |
| `read_kwargs` | no | passed to `pandas.read_csv`, e.g. `sep`, `encoding` |

- **Formats:** `.csv`, `.tsv`, `.parquet`, `.json`, `.jsonl`, `.xlsx`, `.xls`.
- **Labels:** either the codes (`0`, `1`) or the names in `label_meanings`, case-insensitive. A value outside `label_meanings`, or an empty one, raises an error listing the offending values.
- **File selection:** `hf_file`, `split` and `combine_splits` point to files in the folder. If the requested extension does not exist, the same name with another extension is used, so `train_fold_0.parquet` finds `train_fold_0.csv`. Without any of them, the loader uses `path`, then `data.*`, then the only data file in the folder.
- **Fine-tuning and two-phase annotation** need `train_fold_{k}` and `test_fold_{k}` files, as on the Hub.
- **Without ground truth,** the valid classes come from the keys of `label_meanings`, and accuracy metrics are skipped.
- **Binary annotation** also needs a `class_prompts.json` next to the manifest, with one prompt per class; see [Annotation](ANNOTATION.md#binary-annotation). It is not read as data.
- A name that already exists in `datasets_collected.py` is not overwritten; a warning is logged.

The tracked example `data/datasets/exemplo_tickets/` (30 tickets, three classes, two folds) and the experiments in `src/api/experiments/annotation/general_dataset/` show the full setup, and `src/api/experiments/binary_annotation/exemplo_tickets.json` runs binary annotation on the same data. Each folder has a `README.md` guide.

## Text identity and leakage

Every text is identified by `text_id = md5(text.strip())` (`src/utils/get_text_id_from_text.py`). Annotations, folds, predictions and human validation are all joined on this key.

Before training, fine-tuning removes from each test fold every text whose `text_id` also appears in that fold's training set. In the paper this removes 118 test occurrences of 58 DBLP texts that appear in more than one fold.

## Troubleshooting

- **Column not found:** check the columns with `datasets.load_dataset("<repo>")["train"].column_names` and adjust `text_column` and `label_column`.
- **Dataset not found:** private repositories need `huggingface-cli login` or a token in `.env`.
- **Missing split:** list them with `list(datasets.load_dataset("<repo>").keys())` and use only those in `combine_splits`.
