# Datasets

Um dataset é referenciado em todo lugar pelo nome (`dataset_name`): na anotação, no consenso, na anotação em duas fases, no fine-tuning e na validação humana. Ele pode vir do Hugging Face Hub ou de uma pasta local.

## Datasets do Hugging Face

Os datasets do Hub são registrados em `src/config/datasets_collected.py`, em dois dicionários.

`DATASETS` diz onde estão os dados e como lê-los:

```python
DATASETS = {
    "books": {
        "path": "waashk/books",         # repositório no Hub
        "text_column": "text",
        "label_column": "label",        # None se não houver rótulo verdadeiro
        "categories": None,             # None = pega as classes de LABEL_MEANINGS
        "description": "...",           # texto livre
        "prompt": "Book Review",        # como o texto é chamado no prompt
    },
}
```

`LABEL_MEANINGS` dá os nomes das classes, que são o que os modelos veem no prompt:

```python
LABEL_MEANINGS = {
    "books": {"0": "children", "1": "graphic comics", ...},
}
```

O artigo usa as coleções Books, DBLP e AGNews de um benchmark público de classificação de textos (`waashk/books`, `waashk/dblp`, `waashk/agnews`). Cada repositório tem os dados completos em `data.parquet` e dez folds de validação cruzada em `train_fold_{k}.parquet` e `test_fold_{k}.parquet`. Muitas outras coleções do mesmo benchmark já vêm registradas.

Os downloads ficam em cache em `data/.cache/` (defina `cache.dir` no experimento).

### Escolhendo arquivos e amostras

O arquivo de experimento escolhe o que carregar, em `dataset_config`:

| Campo | Significado |
|---|---|
| `hf_file` | um único arquivo do repositório, por exemplo `"data.parquet"` (usado no artigo) |
| `split` | um único split, por exemplo `"train"` |
| `combine_splits` | vários splits concatenados, por exemplo `["train", "test"]` |
| `sample_size` | anota só N textos (`null` = todos) |
| `random_state` | semente da amostra |
| `remove_texts` | pula os textos que já estão no checkpoint do dataset (veja [Anotação](ANNOTATION.md#checkpoints-e-retomada)) |

Comece com um `sample_size` pequeno antes de anotar uma coleção inteira.

## Datasets locais ou privados

Toda pasta `data/datasets/<name>/` que tiver um manifesto `dataset.json` é registrada sozinha, sem mudar código nem reiniciar a API. O nome da pasta é o `dataset_name`. A pasta `data/` está no gitignore, então os dados privados ficam fora do repositório; no Docker, ela é montada em `/app/data`. Defina `LOCAL_DATASETS_DIR` para usar outra pasta raiz.

```
data/datasets/
  tickets/
    dataset.json
    data.csv              # textos a anotar
    train_fold_0.csv      # opcional: folds para fine-tuning e anotação em duas fases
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

| Campo | Obrigatório | Significado |
|---|---|---|
| `text_column` | sim | coluna com os textos |
| `label_meanings` | sim | código → nome da classe, mostrado no prompt |
| `label_column` | não | coluna com o rótulo verdadeiro; `null` para anotar do zero |
| `path` | não | arquivo ou pasta, relativo ao manifesto (padrão: a própria pasta) |
| `prompt` | não | como o texto é chamado no prompt (padrão `"Text"`) |
| `read_kwargs` | não | repassado a `pandas.read_csv`, por exemplo `sep`, `encoding` |

- **Formatos:** `.csv`, `.tsv`, `.parquet`, `.json`, `.jsonl`, `.xlsx`, `.xls`.
- **Rótulos:** podem ser os códigos (`0`, `1`) ou os nomes de `label_meanings`, sem diferenciar maiúsculas de minúsculas. Um valor fora de `label_meanings`, ou vazio, gera um erro que lista os valores problemáticos.
- **Escolha de arquivos:** `hf_file`, `split` e `combine_splits` apontam para arquivos da pasta. Se a extensão pedida não existir, usa-se o mesmo nome com outra extensão, então `train_fold_0.parquet` encontra `train_fold_0.csv`. Sem nenhum deles, o carregador usa `path`, depois `data.*` e, por fim, o único arquivo de dados da pasta.
- **Fine-tuning e anotação em duas fases** precisam dos arquivos `train_fold_{k}` e `test_fold_{k}`, como no Hub.
- **Sem rótulo verdadeiro,** as classes válidas vêm das chaves de `label_meanings`, e as métricas de acurácia são puladas.
- **A anotação binária** também precisa de um `class_prompts.json` ao lado do manifesto, com um prompt por classe; veja [Anotação](ANNOTATION.md#anotação-binária). Esse arquivo não é lido como dado.
- Um nome que já existe em `datasets_collected.py` não é sobrescrito; um aviso vai para o log.

O exemplo versionado `data/datasets/exemplo_tickets/` (30 tickets, três classes, dois folds) e os experimentos em `src/api/experiments/annotation/general_dataset/` mostram a configuração completa, e `src/api/experiments/binary_annotation/exemplo_tickets.json` roda a anotação binária sobre os mesmos dados. Cada pasta tem um guia `README.md`.

## Identidade dos textos e vazamento

Todo texto é identificado por `text_id = md5(text.strip())` (`src/utils/get_text_id_from_text.py`). Anotações, folds, predições e validação humana são todos cruzados por essa chave.

Antes do treino, o fine-tuning remove de cada fold de teste todo texto cujo `text_id` também aparece no conjunto de treino daquele fold. No artigo, isso remove 118 ocorrências de teste de 58 textos do DBLP que aparecem em mais de um fold.

## Problemas comuns

- **Coluna não encontrada:** confira as colunas com `datasets.load_dataset("<repo>")["train"].column_names` e ajuste `text_column` e `label_column`.
- **Dataset não encontrado:** repositórios privados precisam de `huggingface-cli login` ou de um token no `.env`.
- **Split ausente:** liste os splits com `list(datasets.load_dataset("<repo>").keys())` e use só esses em `combine_splits`.
