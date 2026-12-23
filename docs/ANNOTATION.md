# Anotação com LLMs

Várias LLMs rotulam cada texto de forma independente. Cada resposta é convertida em um índice de classe, com `-1` para resposta inválida. Depois, uma etapa de consenso combina os votos. A anotação em duas fases, os datasets derivados e a seleção de instâncias partem dessas mesmas saídas. Já a anotação binária pergunta sim ou não para cada classe.

Código: `src/systems/llm_annotation_system/` (anotação, consenso, datasets derivados e anotação binária em `binary_annotation/`), `src/systems/class_filter_system/` (anotação em duas fases), `src/systems/instance_selection_system/` (BiO-IS).

## Conteúdo

- [Modelos e provedores](#modelos-e-provedores)
- [Prompts](#prompts)
- [Arquivos de experimento](#arquivos-de-experimento)
- [Rodando uma anotação](#rodando-uma-anotação)
- [Checkpoints e retomada](#checkpoints-e-retomada)
- [Respostas inválidas](#respostas-inválidas)
- [Saídas](#saídas)
- [Parâmetros alternativos de decodificação](#parâmetros-alternativos-de-decodificação)
- [Consenso](#consenso)
- [Anotação em duas fases](#anotação-em-duas-fases)
- [Anotação binária](#anotação-binária)
- [Datasets derivados](#datasets-derivados)
- [Seleção de instâncias (BiO-IS)](#seleção-de-instâncias-bio-is)

## Modelos e provedores

Os modelos ficam registrados em `LLM_CONFIGS` (`src/config/llms.py`), indexados por um nome curto usado nos arquivos de experimento:

```python
LLM_CONFIGS["qwen3-8b"] = {
    "provider": "ollama",
    "model_name": "qwen3:8b",
    "params": {},                       # vazio = padrões do Ollama
    "alternative_params": {"alt1": {...}},
    "binary_params": {"reasoning": False},  # opcional, só na anotação binária
}
```

| Provedor | Onde roda | Observações |
|---|---|---|
| `ollama` | localmente, por um servidor Ollama em `http://localhost:11434` | usado no artigo |
| `transformers` | localmente, com pesos do Hugging Face em GPU/CPU | o token só é necessário para pesos restritos (gated) |
| `huggingface` | Hugging Face Inference API | exige `HUGGINGFACEHUB_API_TOKEN`; consome créditos |
| `groq` | API da Groq | exige `GROQ_API_KEY` |

Parâmetros do Ollama aceitos em `params`: `temperature`, `num_predict`, `top_p`, `top_k`, `stop`, `reasoning`.

O artigo usa três modelos via Ollama, com `params: {}`:

| Chave | Modelo no Ollama | Decodificação padrão (temperatura, top-k, top-p, penalidade de repetição) |
|---|---|---|
| `qwen3-8b` | `qwen3:8b` | 0.6, 20, 0.95, 1.0 |
| `deepseek-r1-8b` | `deepseek-r1:8b` (DeepSeek-R1-0528-Qwen3-8B) | 0.6, 40, 0.95, 1.1 |
| `llama3.1-8b` | `llama3.1:8b` | 0.8, 40, 0.90, 1.1 |

Os valores de decodificação são os padrões de cada modelo no Ollama, não configurações deste projeto.

`binary_params` vale só para a [anotação binária](#anotação-binária). O Qwen3 e o DeepSeek-R1 o usam para desligar o modo thinking nesse caso; a anotação multiclasse, incluindo as execuções do artigo, mantém o padrão de cada modelo.

## Prompts

`prompt_type` escolhe um template de `src/config/prompts.py`:

| `prompt_type` | Template |
|---|---|
| `base` | `BASE_ANNOTATION_PROMPT` |
| `few_shot` | `FEW_SHOT_PROMPT`; exige `annotation.few_shot_examples` |
| `chain_of_thought` | `COT_PROMPT`; espera uma linha final `CLASSIFICATION:` |
| `simpler` | `SIMPLER_PROMPT`; usado no artigo |

Um `custom_prompt` não vazio substitui o template. Os templates podem usar estes placeholders:

| Placeholder | Preenchido com |
|---|---|
| `{description}` | o campo `prompt` do dataset, ex.: `Book Review` |
| `{description_lower}` | o mesmo, em minúsculas |
| `{categories}` | uma classe por linha, no formato `- 0: children` |
| `{examples}` | exemplos few-shot (só no few-shot) |
| `{text}` | o texto |

O template do artigo (`simpler`):

```
{description}: {text}. Based on the content of the {description_lower} provided, which of the following categories would it best fit under: {categories}? Just select one of these options. No explanation required. Just the category number.
```

## Arquivos de experimento

Cada execução de anotação é descrita por um arquivo JSON, por convenção em `src/api/experiments/annotation/`. O mesmo JSON é o corpo da requisição de `POST /annotation/`. O schema é `AnnotationRequest` (`src/api/schemas/annotation_experiment/`); chaves desconhecidas são ignoradas.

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

| Chave | Significado |
|---|---|
| `dataset_name`, `dataset_config` | quais dados anotar; veja [Datasets](DATASETS.md#escolhendo-arquivos-e-amostras) |
| `models` | chaves de `LLM_CONFIGS` |
| `prompt_type`, `custom_prompt` | veja [Prompts](#prompts) |
| `annotation.num_repetitions_per_llm` | respostas por modelo e texto; a maioria de cada modelo vai para `<model>_consensus` |
| `annotation.model_strategy`, `rep_strategy` | `parallel` ou `sequential`, entre modelos e entre repetições |
| `annotation.max_concurrent_texts` | textos processados ao mesmo tempo; cada texto consulta todos os modelos, então esse também é o número de requisições simultâneas por modelo |
| `annotation.keep_alive` | por quanto tempo o Ollama mantém os modelos carregados |
| `annotation.use_alternative_params` | veja [Parâmetros alternativos de decodificação](#parâmetros-alternativos-de-decodificação) |
| `annotation.few_shot_examples` | `[{"text": ..., "category": ...}]`, para `few_shot` |
| `cache.enabled`, `cache.dir` | cache de respostas; desativado no artigo |
| `results.dir` | raiz dos resultados; defina sempre, porque o padrão do schema depende da máquina |
| `results.intermediate` | intervalo de gravação do checkpoint, em textos |
| `class_filter` | anotação em duas fases; veja [Anotação em duas fases](#anotação-em-duas-fases) |

Pastas:
- `final_experiments/`: as execuções do artigo. `02_books`, `03_dblp` e `09_agnews` anotam as coleções completas; os arquivos `smoke` usam 300 textos. Eles usam caminhos do Docker (`/app/data/...`).
- `fatorial/`: as execuções repetidas usadas para estudar a variação de uma execução para outra.
- `general_dataset/`: exemplos para um dataset local.

Os experimentos de anotação binária ficam em `src/api/experiments/binary_annotation/`; veja [Anotação binária](#anotação-binária).

## Rodando uma anotação

Script: defina `run_type` e `experiment` em `src/run_annotation.py` e rode o arquivo.

```python
mode = "multiclass"                         # "binary" para anotação binária
run_type = "dataset"                        # ou "single_text" para um teste rápido
experiment = "final_experiments/02_books"   # caminho dentro de src/api/experiments/annotation/, sem .json
```

```bash
poetry run python -m src.run_annotation
```

API: `POST /annotation/` com o JSON como corpo. O job entra na fila única da API e espera qualquer job que esteja à frente, de anotação ou de fine-tuning, já que os jobs rodam um de cada vez; veja [API](API.md#fila-de-jobs).

Antes da primeira chamada cronometrada, cada modelo recebe uma requisição de aquecimento, que é descartada. A latência por texto vai para `<model>_annotation_time_sec`.

## Checkpoints e retomada

As anotações são acrescentadas a um checkpoint a cada `results.intermediate` textos, em `<results.dir>/<dataset>/intermediate.csv`. Uma execução pula os `text_id`s que já estão nesse arquivo, então uma execução interrompida ou cancelada continua de onde parou. No fim, o checkpoint inteiro vira o `annotations.csv` da execução.

O checkpoint é **por dataset, não por execução**. Antes de anotar do zero um dataset que já foi anotado, tire o `intermediate.csv` do lugar; senão, as linhas dele serão misturadas à nova execução.

## Respostas inválidas

`src/systems/llm_annotation_system/core/response_processor.py` transforma cada resposta em um índice de classe:

1. Uma resposta vazia é inválida.
2. Se a resposta tiver uma linha `CLASSIFICATION:`, só o texto depois dela é usado.
3. O texto é lido como inteiro; se não der, vale o primeiro inteiro que aparecer nele. Sem nenhum inteiro, a resposta é inválida.
4. Um inteiro fora das classes válidas é inválido.

Uma exceção durante a chamada ao modelo também gera resposta inválida. Respostas inválidas são gravadas como `-1`; o texto bruto da resposta não é guardado. No artigo, o DeepSeek-R1 deu 209 respostas inválidas no Books, 161 no DBLP e 283 no AGNews, e o Llama 3.1 deu 2 no Books.

## Saídas

`<results.dir>/<dataset>/<YYYY-MM-DD_HH-MM-SS>/`:

- `annotations.csv`:
  - `text_id`, `text`, `text_len` e, nas execuções mais recentes, `run_env`;
  - para cada modelo `<m>`: `<m>_rep1` (e mais `_repN`), `<m>_rep1_conf`, `<m>_consensus`, `<m>_consensus_score`, `<m>_annotation_time_sec`;
  - `ground_truth`.
  As colunas de confiança ficam vazias com o Ollama, que roda sem log-probabilidades.
- `model_metrics.csv`: por modelo, `accuracy`, `f1_macro`, `precision_macro` e `recall_macro` sobre as respostas válidas, além de `coverage`, `error_rate` e `invalid_predictions_rate`.

As etapas seguintes acrescentam `consensus/`, `summary/`, `perspectivismo/`, `instance_selection/` e `finetuning/` à mesma pasta.

## Parâmetros alternativos de decodificação

Cada modelo pode definir variantes em `alternative_params`. `annotation.use_alternative_params` escolhe quais rodam. A variante N roda com o nome `<model>_altN`, que também é o prefixo das suas colunas. `"base"` significa os `params` normais.

| Valor (com `models: ["llama3.1-8b", "qwen3-8b"]`) | Modelos executados |
|---|---|
| `false` (padrão) | `llama3.1-8b`, `qwen3-8b` |
| `"alt2"` | `llama3.1-8b_alt2`, `qwen3-8b_alt2` |
| `["base", "alt2"]` | base e alt2 de cada modelo |
| `{"llama3.1-8b": "alt1"}` | `llama3.1-8b_alt1`, `qwen3-8b` |
| `{"qwen3-8b": ["base", "alt1"]}` | `llama3.1-8b`, `qwen3-8b`, `qwen3-8b_alt1` |
| `true` | base e todas as variantes de cada modelo |

Uma variante desconhecida, ou um modelo no dicionário que não está em `models`, é rejeitado antes de a execução começar (HTTP 422 na API).

## Consenso

A etapa de consenso combina, para cada texto, os votos dos modelos (colunas `<model>_consensus`).

Script: em `src/run_consensus.py`, defina `mode = "multiclass"`, `dataset_name`, `specific_date` (a pasta da execução, ou `"latest"` para a modificada mais recentemente), `consensus_threshold` e `consensus_strategy`, e passe `results_dir="data/results"` para `ConsensusConfig`. Depois rode:

```bash
poetry run python -m src.run_consensus
```

API: `POST /consensus/` com um corpo como o de `src/api/experiments/consensus/final_experiments/02_books.json`.

Prefira uma data explícita a `"latest"`, já que qualquer pasta mais nova do mesmo dataset seria escolhida.

Para cada texto:
- `consensus_score` é a fração do voto mais comum;
- `is_problematic` marca um empate entre os dois votos mais comuns, como em três votos diferentes;
- `resolved_annotation` é o rótulo majoritário.

Abaixo de `consensus_threshold`, a estratégia decide: `majority_vote`, `weighted_vote`, `unanimous_only` ou `remove_outliers` (configurações em `src/config/conflict_resolution.py`). Aqui um `-1` conta como voto; as etapas seguintes descartam os textos com votos inválidos.

Saídas, na pasta da execução:
- `consensus/dataset_consenso.csv`: as anotações mais as colunas de consenso, sem os textos problemáticos. Esse arquivo alimenta o fine-tuning e a validação humana.
- `consensus/pairwise_agreement.csv` e `consensus/cohens_kappa.csv`; o κ de Fleiss é informado em `summary/sumario_experimento.json`.
- `consensus/problematic_cases.csv`: textos com score de consenso abaixo de 0,6. O fine-tuning remove esses textos.
- `summary/alta_confianca.csv` e `summary/necessita_revisao.csv`: textos no limiar ou acima dele, e abaixo dele.

### Padrões de voto

Com três modelos, um texto é:
- **inválido** se algum voto for `-1`;
- **todos diferentes** se os três votos válidos forem distintos;
- **unânime** (3x0) se todos concordarem;
- **dividido** (2x1) nos demais casos.

Num voto dividido, dois modelos escolhem o rótulo majoritário M e o modelo discordante d escolhe o rótulo m.

## Anotação em duas fases

A anotação em duas fases reduz a lista de classes antes de consultar as LLMs (`src/systems/class_filter_system/`). Ela roda por fold externo da validação cruzada:

1. O fold de treino é deduplicado por `text_id` e dividido em `n_inner_folds` partes; a parte `holdout_fold_index` fica reservada (held out).
2. **Fase 1:** um classificador TF-IDF + regressão logística, treinado nas outras partes, ranqueia as classes de cada texto reservado. O recall@k é medido para cada valor de `k_sweep`.
3. **Fase 2:** as LLMs anotam os textos reservados em zero-shot, vendo só as `k` classes candidatas do topo, em ordem crescente de código, para que o ranking não seja revelado. Uma resposta fora das candidatas é inválida.
4. Com `run_baseline`, os mesmos textos também são anotados com todas as classes.

Ative com um bloco `class_filter` no arquivo de experimento:

```json
"class_filter": {"enabled": true, "method": "logistic_regression", "k": 3, "k_sweep": [2, 3, 4],
                 "n_inner_folds": 5, "holdout_fold_index": 0, "run_baseline": false, "resume_from": null}
```

Rode com `src/run_two_phase_annotation.py` (defina `experiment`) ou via `POST /annotation/`, que detecta o bloco. Prompts few-shot não são suportados.

As saídas vão para `<results.dir>/<dataset>/two_phase/<timestamp>/`:
- por fold: `fold_N/recall_at_k.csv`, `fold_N/filter_report.json`, `fold_N/filtered/annotations.csv` e o `fold_N/baseline/` opcional;
- na raiz: `recall_at_k_all_folds.csv`, `recall_at_k_aggregated.csv`, `config.json` e `_checkpoints/`.

Para retomar uma execução, defina `class_filter.resume_from` com o timestamp dela.

Scripts relacionados:
- `scripts/run_consensus_two_phase.py` roda o consenso por fold;
- `scripts/compare_filtered_vs_baseline.py` compara as anotações filtradas e as do baseline nos mesmos textos;
- `scripts/recompute_recall.py` recalcula o recall@k de uma execução antiga.

Os padrões ficam em `src/config/class_filter.py`.

## Anotação binária

A anotação binária pergunta a cada modelo **sim ou não para cada classe**, com um prompt por classe, em vez de pedir a classe do texto. Com 23 classes e 3 modelos, cada texto recebe 23 × 3 = 69 perguntas. Um texto pode receber vários "sim", então o resultado é um conjunto de rótulos, não um rótulo único. Ela foi criada para uma tarefa multirrótulo de classificação indicativa de conteúdo e não é usada no artigo.

Código: `src/systems/llm_annotation_system/binary_annotation/`, mais `pipeline_binary.py` e `consensus/pipeline_binary.py` no mesmo pacote. São duas etapas, sempre nesta ordem:

| Etapa | O que faz | Script | API |
|---|---|---|---|
| 1. Anotação | pergunta a todos os modelos sim ou não para todas as classes | `mode = "binary"` em `src/run_annotation.py` | `POST /binary-annotation/` |
| 2. Consenso | combina as respostas dos modelos para cada par texto × classe | `mode = "binary"` em `src/run_consensus.py` | `POST /binary-annotation/consensus` |

### Preparando um dataset

A anotação binária lê os mesmos datasets locais da anotação multiclasse (veja [Datasets](DATASETS.md#datasets-locais-ou-privados)); `label_column` pode ser `null`. Ela também precisa de um prompt por classe, por padrão em `data/datasets/<dataset>/class_prompts.json`. Outro nome ou caminho de arquivo vai em `class_prompts_file`, e os prompts também podem ser passados direto no experimento, em `class_prompts`.

Toda classe de `label_meanings` precisa de um prompt. A chave é o código da classe (`"0"`) ou o nome dela. Cada classe aceita uma de duas formas:

```jsonc
{
    // 1) Descrição e exemplos, encaixados no template padrão (BINARY_CLASS_PROMPT)
    "0": {
        "description": "Description of the label...",
        "examples": [
            "A situation that illustrates the label.",              // texto livre → "- <text>"
            {"text": "example message", "answer": "SIM"}            // → "- Mensagem: ... → Resposta: SIM"
        ]
    },
    // 2) O prompt completo da classe, com {text} onde entra a mensagem
    "2": "... <mensagem>{text}</mensagem> ... Responda {\"resposta\": \"SIM\"} ou {\"resposta\": \"NAO\"}"
}
```

- O template padrão é o `BINARY_CLASS_PROMPT`, em `src/config/prompts.py`, escrito em português para uma tarefa de classificação indicativa de conteúdo. Os placeholders dele são `{text}`, `{description}` (o campo `prompt` do manifesto), `{class_name}` (o nome em `label_meanings`), `{class_description}` e `{examples}` (um exemplo por linha).
- `custom_prompt` no experimento substitui esse template. Ele pode usar `{text}`, `{class_name}`, `{class_code}`, `{class_description}`, `{examples}`, `{description}` e `{description_lower}`. Um placeholder desconhecido, como `{message}`, interrompe a execução com erro; outras chaves, como as de um formato de saída em JSON, continuam como texto.
- `answer` nos exemplos pode ser `SIM`/`NAO`, `sim`/`não` ou `yes`/`no`, e entra no prompt do jeito que foi escrito.
- O prompt mais longo, somado à resposta, precisa caber na janela de contexto do Ollama (`OLLAMA_CONTEXT_LENGTH`). Descrições longas ou muitos exemplos podem ultrapassá-la.

O dataset de exemplo `data/datasets/exemplo_tickets/` tem um `class_prompts.json`.

### Arquivo de experimento

Os experimentos binários ficam em `src/api/experiments/binary_annotation/`. O mesmo JSON é o corpo da requisição de `POST /binary-annotation/`; o schema é `BinaryAnnotationRequest` (`src/api/schemas/binary_annotation_experiment/`).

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

| Chave | Significado |
|---|---|
| `dataset_name`, `dataset_config`, `models` | como na [anotação multiclasse](#arquivos-de-experimento) |
| `keep_columns` | colunas do dataset copiadas para as planilhas de saída, ex.: `["message_id"]`; uma coluna ausente só gera um aviso no log |
| `class_prompts_file`, `class_prompts` | de onde vêm os prompts das classes; veja [Preparando um dataset](#preparando-um-dataset) |
| `custom_prompt` | substitui o template padrão |
| `annotation.class_strategy` | se as classes de um texto são perguntadas em `parallel` ou `sequential` (no lugar de `rep_strategy`) |
| `annotation.max_concurrent_classes` | perguntas simultâneas por modelo; os textos vão um de cada vez |
| `annotation.use_alternative_params`, `model_strategy`, `keep_alive` | como na anotação multiclasse |
| `cache.dir` | só para downloads do Hugging Face; não há cache de respostas |
| `results.dir`, `results.intermediate` | raiz dos resultados e intervalo do checkpoint, em textos |

Não há repetições por modelo: cada modelo responde cada pergunta uma vez.

Mantenha `max_concurrent_classes` igual ou abaixo do `OLLAMA_NUM_PARALLEL` do Ollama e fixo durante toda a execução, porque a latência de cada resposta (`annotation_time_sec`) depende dele. Com a GPU saturada, um valor maior quase não muda a velocidade.

### Modelos e thinking

O modo thinking do Qwen3 e do DeepSeek-R1 é desligado na anotação binária por meio de `binary_params` em `src/config/llms.py`, para que eles respondam direto. O Mistral não tem modo thinking. Use o Ollama 0.17.1: versões mais novas ignoram o pedido para desligar o thinking no DeepSeek-R1, que continua raciocinando escondido e fica muito mais lento (veja [Implantação](DEPLOYMENT.md#versão-do-ollama)).

### Rodando e acompanhando

Script: em `src/run_annotation.py`, defina `mode = "binary"`, `run_type` e `experiment` (um nome de arquivo em `src/api/experiments/binary_annotation/`, sem `.json`) e rode `poetry run python -m src.run_annotation`.

API: `POST /binary-annotation/` com o experimento como corpo devolve um `annotation_id`. O job entra na mesma fila dos outros jobs de GPU, então começa como `queued` e passa a `running` quando o worker o pega. Os jobs binários compartilham o registro da anotação:

- `GET /annotation/{annotation_id}`: status, progresso e mensagem;
- `POST /annotation/{annotation_id}/cancel`: cancela o job, esteja ele na fila ou em execução; as respostas já dadas ficam no checkpoint;
- `GET /queue/`: o job em execução, os que estão na fila e se o worker está vivo.

O log do worker começa com `Total de perguntas … | Já no checkpoint … | A fazer …` e depois mostra uma barra de progresso, `Anotando (binário)`, com o tempo restante.

### Retomando e recomeçando

As respostas são salvas em `<results.dir>/<dataset>/binary/intermediate.csv`, uma linha por texto, classe e modelo. Assim como o checkpoint multiclasse, ele é **por dataset, não por execução**.

- **Retomar:** envie o mesmo experimento de novo. Só as perguntas que faltam são feitas; o log mostra quantas já estavam no checkpoint. Com `remove_texts: true`, os textos que já estão no checkpoint são descartados antes da anotação, mas as planilhas de saída continuam com todas as linhas do dataset. Com `false`, o checkpoint ainda pula as perguntas já respondidas, então acrescentar um modelo gera perguntas só para esse modelo.
- **Recomeçar:** tire o `intermediate.csv` do lugar antes de enviar. Faça isso sempre que mudar algo que altera as respostas: modelos, prompts ou a versão do Ollama.

### Leitura das respostas

`src/systems/llm_annotation_system/core/binary_response_processor.py` lê cada resposta como sim (`1`), não (`0`) ou inválida (`-1`). O raciocínio dentro de `<think>`, `<thinking>` ou `<reasoning>` é ignorado, mesmo sem a tag de abertura ou quando vem cortado.

1. **Um campo de resposta,** com ou sem JSON, markdown ou texto em volta: `{"resposta": "SIM"}`, `{'resposta': 'nao'}`, `{"resposta": true}`, `Resposta: SIM`, `**Resposta final:** NÃO`, `A resposta é SIM`, `{"answer": "yes"}`. Sem `resposta` ou `answer`, campos como `rotulo`, `decisão` ou `label` só contam se o valor for sim ou não. Valores conflitantes na mesma resposta, como `"SIM" ou "NAO"`, dão `-1`.
2. **Sem campo,** só uma resposta curta e isolada no início: `SIM`, `**Não.**`, `Sim, ...`, `SIM - ...`.
3. **Qualquer outra coisa** é inválida, ex.: `talvez`, `N/A` ou `Não há indícios...`. Uma resposta inválida é melhor que uma adivinhada, já que "no" e "não" aparecem com frequência no meio de frases em português.

Valores aceitos, sem diferenciar maiúsculas de minúsculas: `SIM`, `S`, `yes`, `true`, `verdadeiro`, `1` e `NÃO`, `NAO`, `N`, `no`, `false`, `falso`, `0`.

### Consenso binário

Com a anotação concluída, rode o consenso. O corpo é o mesmo de `POST /consensus/`, sem `categories`:

```json
{
  "dataset_name": "exemplo_tickets",
  "results_dir": "data/results",
  "specific_date": "2026-10-22_16-35-47",
  "consensus_threshold": 0.8,
  "consensus_strategy": "majority_vote"
}
```

- `specific_date` é a pasta da execução dentro de `<results_dir>/<dataset>/binary/`. Prefira esse campo a `"latest"`, que escolhe a pasta modificada mais recentemente.
- Defina sempre `results_dir`, porque o padrão do schema depende da máquina.
- O status fica em `GET /consensus/{job_id}`. Os jobs de consenso rodam fora da fila.

O consenso multiclasse roda sem alterações, tratando cada par texto × classe como um item (o `text_id` dele em `annotations.csv` é `<text_id>:<class>`). Com três modelos e os padrões, vence a resposta majoritária. Quando os modelos empatam, por exemplo quando um diz sim, outro diz não e o terceiro dá resposta inválida, a primeira resposta é mantida e o item é marcado como problemático. Quando há rótulo verdadeiro, o rótulo de um item é `1` se a classe for a classe verdadeira do texto, e o consenso é validado em relação a ele.

### Saídas da anotação binária

```
<results.dir>/<dataset>/binary/
├── intermediate.csv               ← checkpoint do dataset: uma linha por (texto, classe, modelo)
└── <YYYY-MM-DD_HH-MM-SS>/
    ├── binary_labels_<model>.csv  ← anotação: um por modelo, uma coluna por classe
    ├── annotations.csv            ← anotação: um item por (texto, classe), a entrada do consenso
    ├── prompts.json               ← anotação: o prompt usado em cada classe
    ├── class_metrics.csv          ← anotação, só com rótulo verdadeiro: precisão, recall e F1 por classe e modelo
    ├── binary_labels.csv          ← consenso: uma coluna por classe com a resposta resolvida
    ├── consensus/                 ← consenso: os artefatos do consenso multiclasse
    └── summary/                   ← consenso: alta_confianca.csv, necessita_revisao.csv, sumario_experimento.json
```

- Nas planilhas, `1` = sim, `0` = não e `-1` = inválida.
- Os arquivos `binary_labels*.csv` têm uma linha para cada linha do dataset carregado, com as `keep_columns` primeiro. Textos repetidos são anotados uma vez e repetem as mesmas respostas em cada linha.
- Sem rótulo verdadeiro, as métricas são puladas e todo o resto fica igual.

### Problemas comuns

| Sintoma | Causa | Solução |
|---|---|---|
| HTTP 503 `Redis indisponível` | o Redis não está rodando | suba o Redis; veja [API](API.md#subindo-o-servidor) |
| O job fica em `queued` e a mensagem diz que nenhum worker está rodando | o worker não está rodando | suba o worker com `poetry run python -m src.api.worker` |
| O DeepSeek-R1 leva 10 s ou mais por pergunta, ou responde coisas sem sentido | uma versão do Ollama que ignora `think=false` | confira se `ollama --version` é 0.17.1 |
| Um modelo some do `ollama ps` | faltou memória na GPU e o Ollama o descarregou | reduza `OLLAMA_NUM_PARALLEL` ou o tamanho do contexto |
| Muitas respostas `-1` | o modelo respondeu fora do formato esperado | procure avisos `Resposta sem sim/não reconhecível` no log |

Para contar as respostas inválidas por modelo:

```bash
poetry run python -c "
import pandas as pd
df = pd.read_csv('data/results/<dataset>/binary/intermediate.csv')
print(df.groupby('model')['answer'].apply(lambda s: f'{(s == -1).sum()} invalid of {len(s)}'))"
```

## Datasets derivados

- **Perspectivismo** (`src/run_perspectivism.py`): uma linha por voto de modelo (`text_id, text, label, llm, label_description`), sem os votos inválidos. Gravado em `perspectivismo/dataset_perspectivismo.csv`.
- **Distribuições de votos** (`soft_labels/soft_label_dataset_builder.py`): para cada texto, a distribuição normalizada dos votos válidos, ex.: 2/3 e 1/3 num voto dividido.
- **Alvos de controle** (`soft_labels/control_target_builder.py`): label smoothing, uma minoria aleatória e uma minoria permutada.

As distribuições de votos e os alvos de controle são montados na hora pelo fine-tuning; veja [Fine-tuning](FINE_TUNING.md#alvos-de-treino).

## Seleção de instâncias (BiO-IS)

`src/run_instance_selection.py` aplica o BiO-IS aos rótulos de consenso. O BiO-IS treina uma regressão logística calibrada fora do fold (out of fold) e depois remove as instâncias redundantes (acertos com alta confiança, à taxa `beta`) e as provavelmente ruidosas (erros com baixa entropia, à taxa `theta`).

- `mode = "single"` roda uma configuração.
- `mode = "sweep"` roda vários valores de um parâmetro.

As saídas vão para `instance_selection/<method>_<params>_seed<N>/`: `dataset_filtrado.csv`, `instancias_removidas.csv` e `instance_selection_report.json`. Uma varredura (sweep) também grava `sweep_<param>.csv`. Os padrões ficam em `src/config/instance_selection.py`. O fine-tuning pode aplicar a mesma seleção; veja [Fine-tuning](FINE_TUNING.md#seleção-de-instâncias).
