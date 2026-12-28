# Annotation examples for a local dataset

Ready-made experiments for a dataset that **does not come from the Hugging Face Hub**: proprietary, internal, or any folder registered in `data/datasets/<name>/` with a `dataset.json` (see [`docs/DATASETS.md`](../../../../../docs/DATASETS.md) and [`data/datasets/exemplo_tickets/README.md`](../../../../../data/datasets/exemplo_tickets/README.md)).

All of them use the example dataset `exemplo_tickets`. For your own dataset, change only `dataset_name` to the folder name; no other field changes because the dataset is local.

| File | Purpose |
|---|---|
| `basico.json` | smallest configuration: 3 models, 1 repetition, sequential |
| `completo.json` | every annotation field filled in, explained below |
| `few_shot.json` | few-shot prompt with labeled examples |
| `custom_prompt.json` | a custom prompt, written in the dataset's language (Portuguese), instead of the templates |

Run: `POST /annotation/` with the file's content as body, or set `experiment` in `src/run_annotation.py` to `general_dataset/<file>` (without `.json`).

---

## Experiment fields

```jsonc
"dataset_name": "exemplo_tickets",   // folder name in data/datasets/

"dataset_config": {
    "split": null,            // file of the folder to use (e.g. "train_fold_0"); null = the default
    "hf_file": null,          // exact file, when the name does not follow the split pattern
    "combine_splits": null,   // joins several files: ["train_fold_0", "train_fold_1"]
    "sample_size": 10,        // sample for a test; null = whole dataset
    "random_state": 42,       // sampling seed
    "remove_texts": true      // skips texts already annotated (the dataset's checkpoint)
},

"models": ["qwen3-8b", "llama3.1-8b"],   // keys of src/config/llms.py

"prompt_type": "base",   // base | simpler | chain_of_thought | few_shot
"custom_prompt": "",     // when filled, replaces the whole prompt_type

"annotation": {
    "num_repetitions_per_llm": 3,   // answers per model (internal consensus)
    "use_alternative_params": false,// false | "alt1" | ["base","alt1"] | {"qwen3-8b": "alt2"}
    "model_strategy": "parallel",   // models in parallel or sequential
    "rep_strategy": "parallel",     // repetitions in parallel or sequential
    "max_concurrent_texts": 5,      // texts in flight at once
    "keep_alive": "24h",            // how long Ollama keeps the model in VRAM
    "few_shot_examples": null       // required only when prompt_type = "few_shot"
},

"cache": { "enabled": false, "dir": "data/.cache" },
"results": { "intermediate": 50, "dir": "data/results" },  // checkpoint every N texts
```

The same paths work inside Docker, where the working directory is `/app`.

---

## Prompt types

The classes come from the manifest's `label_meanings` and are rendered as `- <code>: <name>`; the LLM answers with the code. The manifest's `prompt` (e.g. `"Support ticket"`) is used as the name of the text type inside the prompt.

| `prompt_type` | When to use |
|---|---|
| `simpler` | one direct sentence; used in the paper |
| `base` | detailed expert-annotator instructions |
| `chain_of_thought` | asks for step-by-step analysis before the classification |
| `few_shot` | shows labeled examples before the text to classify |

### Few-shot

The examples go in the experiment, under `annotation.few_shot_examples`:

```json
"prompt_type": "few_shot",
"annotation": {
    "few_shot_examples": [
        {"text": "A cobrança veio duplicada neste mês.", "category": "0"},
        {"text": "O sistema trava na tela de login.", "category": "suporte técnico"}
    ]
}
```

- `category` accepts the class **code** (`"0"`) or **name** (`"suporte técnico"`, case-insensitive). Either way the prompt shows the code, which is the format asked for in the answer.
- The same examples apply to every model and every text: they enter the template once, in place of `{examples}`.
- Choose examples that are **not** in the set to annotate, so the model is not measured on what it has already seen.
- Without `few_shot_examples`, the API rejects the experiment with 422.
- Few-shot **does not combine** with `class_filter.enabled=true`: two-phase annotation requires the LLM to be zero-shot with respect to the labeled data (also rejected with 422).

The final prompt looks like this (excerpt):

```
You are an expert data annotator. Below are examples of correctly classified texts:

Text: A cobrança veio duplicada neste mês.
Category: 0

Text: O sistema trava na tela de login.
Category: 1

Now, classify the following text using the same criteria:

**Text to classify (Support ticket):**
{text}

**Available Categories:**
- 0: financeiro
- 1: suporte técnico
- 2: comercial
```

### Custom prompt (`custom_prompt.json`)

`custom_prompt` replaces the whole template and **ignores `prompt_type`** (the field stays in the JSON only because it is required). Useful to write the prompt in the dataset's language or with your domain's rules:

```json
"custom_prompt": "Você é um analista de atendimento...\n\n{description}: {text}\n\nCategorias disponíveis:\n{categories}\n\nCategoria (apenas o número):"
```

- Available placeholders: `{text}`, `{categories}`, `{description}` and `{description_lower}`. Any other key between `{}` breaks the template formatting.
- `{text}` is required: it is where each text of the dataset goes.
- Ask for **only the category number**: the answer goes through the same parser as the other prompts, and free text becomes an invalid label (`-1`).
- Line breaks in JSON are written as `\n`.
