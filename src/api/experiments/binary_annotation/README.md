# Binary annotation experiments

Experiments for binary annotation: each model answers yes or no for each class. The full guide (class prompts, experiment fields, running, consensus, outputs and troubleshooting) is in [`docs/ANNOTATION.md`](../../../../docs/ANNOTATION.md#binary-annotation).

| File | Purpose |
|---|---|
| `exemplo_tickets.json` | 10 texts of the example dataset `exemplo_tickets`, with the prompts in `data/datasets/exemplo_tickets/class_prompts.json` |
| `cenario_*.json` | one per scenario of a content-rating study (`data/datasets/CENARIO_*`, not in the repository), with `keep_columns: ["message_id"]` |

Run: `POST /binary-annotation/` with the file's content as body, or set `mode = "binary"` and `experiment = "<file>"` (without `.json`) in `src/run_annotation.py`. Then run the consensus with `POST /binary-annotation/consensus`, or `mode = "binary"` in `src/run_consensus.py`.
