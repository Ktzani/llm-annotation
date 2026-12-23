# Experimentos de anotação binária

Experimentos de anotação binária: cada modelo responde sim ou não para cada classe. O guia completo (prompts das classes, campos do experimento, execução, consenso, saídas e problemas comuns) está em [`docs/ANNOTATION.md`](../../../../docs/ANNOTATION.md#anotação-binária).

| Arquivo | Para que serve |
|---|---|
| `exemplo_tickets.json` | 10 textos do dataset de exemplo `exemplo_tickets`, com os prompts de `data/datasets/exemplo_tickets/class_prompts.json` |
| `cenario_*.json` | um por cenário de um estudo de classificação indicativa de conteúdo (`data/datasets/CENARIO_*`, fora do repositório), com `keep_columns: ["message_id"]` |

Para rodar: faça `POST /binary-annotation/` com o conteúdo do arquivo no corpo, ou defina `mode = "binary"` e `experiment = "<file>"` (sem `.json`) em `src/run_annotation.py`. Depois rode o consenso com `POST /binary-annotation/consensus`, ou com `mode = "binary"` em `src/run_consensus.py`.
