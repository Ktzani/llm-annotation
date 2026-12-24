# Reproduzindo o artigo

O artigo pergunta o que um classificador consegue aprender com a parte do voto que o voto majoritário descarta. Três LLMs votam em todos os documentos de três coleções. Avaliadores humanos auditam uma amostra dos votos. Modelos estudantes RoBERTa são treinados com o rótulo majoritário, com a distribuição de votos e com controles.

Este guia liga cada parte do artigo aos arquivos de configuração e aos comandos deste repositório.

| Etapa | Coleções | Precisa de GPU | Guia |
|---|---|---|---|
| 1. Anotar com três LLMs | Books, DBLP, AGNews | sim | [Anotação](ANNOTATION.md) |
| 2. Consenso e padrões de voto | Books, DBLP, AGNews | não | [Anotação](ANNOTATION.md#consenso) |
| 3. Auditoria humana | Books, DBLP | não | [Validação humana](HUMAN_VALIDATION.md) |
| 4. Treinar os modelos estudantes | Books, DBLP | sim | [Fine-tuning](FINE_TUNING.md) |
| 5. Análises e testes | Books, DBLP (AGNews só nos votos) | não | abaixo |

## Preparação

1. Instale o projeto ([Primeiros passos](GETTING_STARTED.md)).
2. Instale o **Ollama 0.17.1** e suba-o com as configurações de servidor do artigo ([Implantação](DEPLOYMENT.md#configurações-do-servidor-ollama)).
3. As coleções e seus dez folds vêm do Hugging Face Hub: `waashk/books`, `waashk/dblp` e `waashk/agnews`.

Os arquivos de experimento em `src/api/experiments/*/final_experiments/` usam os caminhos do Docker, `/app/data/results` e `/app/data/.cache`. Fora do Docker, troque-os por `data/results` e `data/.cache`.

## 1. Anotação

Cada documento é anotado uma vez por cada modelo, em zero-shot, com o prompt `simpler` e a lista completa de classes:
- modelos `qwen3-8b`, `deepseek-r1-8b` e `llama3.1-8b`, com a decodificação padrão do Ollama;
- 15 documentos simultâneos por modelo (`max_concurrent_texts: 15`);
- respostas inválidas codificadas como `-1`.

| Coleção | Arquivo de experimento |
|---|---|
| Books | `src/api/experiments/annotation/final_experiments/02_books.json` |
| DBLP | `src/api/experiments/annotation/final_experiments/03_dblp.json` |
| AGNews | `src/api/experiments/annotation/final_experiments/09_agnews.json` |

Rode cada um com `src/run_annotation.py` (`run_type = "dataset"`) ou `POST /annotation/`. Cada execução cria `data/results/<collection>/<timestamp>/annotations.csv`. Antes, tire do lugar qualquer `data/results/<collection>/intermediate.csv` antigo ([por quê](ANNOTATION.md#checkpoints-e-retomada)).

Os arquivos `smoke` da mesma pasta anotam 300 documentos e servem para conferir a instalação.

## 2. Consenso e padrões de voto

Rode o consenso sobre cada execução de anotação, com limiar 0,8 e `majority_vote`. Use os corpos de requisição em `src/api/experiments/consensus/final_experiments/`, com `specific_date` definido como o timestamp da sua execução:

```bash
curl -X POST http://localhost:8000/consensus/ -H "Content-Type: application/json" \
     -d @src/api/experiments/consensus/final_experiments/02_books.json
```

Isso grava `consensus/dataset_consenso.csv`, que alimenta o fine-tuning e a auditoria humana. A acurácia e o macro-F1 de cada modelo já estão no `model_metrics.csv` da execução de anotação.

Padrões de voto (veja [padrões de voto](ANNOTATION.md#padrões-de-voto)) esperados com as anotações do artigo:

| Coleção | Classes | Anotados | Inválidos | Todos diferentes | Unânimes | Divididos |
|---|---|---|---|---|---|---|
| Books | 8 | 33.594 | 211 | 766 | 23.007 | 9.610 |
| DBLP | 10 | 38.053 | 161 | 1.024 | 25.823 | 11.045 |
| AGNews | 4 | 127.600 | 283 | 318 | 114.596 | 12.403 |

A amostragem das LLMs não é determinística, então uma nova execução de anotação dá contagens próximas, mas não idênticas.

## 3. Auditoria humana

Três avaliadores por coleção julgaram amostras dos grupos A, B e C em rodadas, usando a aplicação web em `src/systems/human_validation_system/`. O protocolo, as regras de desfecho e o estimador estão em [Validação humana](HUMAN_VALIDATION.md).

- Books usou as rodadas 1–7 e DBLP, as rodadas 1–10.
- A amostra é uma função determinística da semente e do arquivo de consenso. Rodar a aplicação sobre o mesmo `dataset_consenso.csv` sorteia os mesmos documentos na mesma ordem.
- Os julgamentos em si não podem ser regenerados. A partir da planilha consolidada, as estimativas são recalculadas pela ação **Recalcular métricas** da aplicação. `src/notebooks/mq/validacao_apoio_pareado.ipynb` calcula a análise pareada de suporte.

## 4. Modelos estudantes

O RoBERTa-base passa por fine-tuning com validação cruzada em dez folds, treinando em nove folds e testando no décimo:
- 20 épocas, taxa de aprendizado 5e-5, weight decay 0,01;
- comprimento máximo de 256 tokens;
- tamanhos de batch 64 (treino) e 128 (avaliação).

O fold de teste mantém todos os documentos com o rótulo do benchmark, exceto os textos que também aparecem no fold de treino.

Cada execução corresponde a um arquivo em `src/api/experiments/fine_tuning/final_experiments/`. Os arquivos da semente 42 não têm sufixo de semente; os demais terminam em `_seed43` ou `_seed44`.

| Alvo | `training_mode` | Sementes | Arquivos de Books | Arquivos de DBLP |
|---|---|---|---|---|
| Majority | `aggregated` | 42, 43, 44 | `02_books_regime_majoritario*.json` | `03_dblp_regime_majoritario*.json` |
| Votes | `soft_labels` | 42, 43, 44 | `02_books_regime_soft_labels*.json` | `03_dblp_regime_soft_labels*.json` |
| Permuted | `permuted_minority` | 42, 43, 44 | `02_books_regime_minoria_permutada*.json` | `03_dblp_regime_minoria_permutada*.json` |
| Smooth | `label_smoothing` | 42 | `02_books_regime_label_smoothing.json` | `03_dblp_regime_label_smoothing.json` |
| Random | `shuffled_minority` | 42 | `02_books_regime_minoria_embaralhada.json` | `03_dblp_regime_minoria_embaralhada.json` |

São 22 execuções de dez folds cada.
- Os arquivos terminados em `_retomada` retomam uma execução interrompida com `resume_from`; pule-os numa reprodução do zero.
- Defina `dataset.specific_date` em cada arquivo com a sua execução de anotação, porque os arquivos fixam as datas do artigo.
- Os outros arquivos da pasta (`sem_is`, `bio_is`, `curva_bio_is`, `perspectivismo`, `regime_majoritario_x3`) são de experimentos anteriores, não deste artigo.

Cada execução grava um `predictions.csv` por fold, com as probabilidades de todas as classes. Todos os resultados dos modelos estudantes no artigo são calculados a partir desses arquivos.

## 5. Análises e testes

`src/notebooks/mq/resultados_acl.ipynb` recalcula todas as tabelas de resultados a partir das execuções salvas, em CPU, em cerca de um minuto:
- os arquivos de consenso;
- as predições dos folds;
- os mapeamentos do Permuted;
- as planilhas e os registros (ledgers) da validação humana.

Defina `RESULTS_DIR` e `HV_DIR` no topo do notebook com as suas pastas. O notebook grava os CSVs em `<RESULTS_DIR>/mq/resultados_acl/`, e a última célula os compara com uma cópia de referência, quando houver uma.

As análises usam o fold de teste como unidade: os contrastes são agregados pela média das sementes dentro de cada fold, e o erro padrão usa a correção de Nadeau–Bengio (veja [Estatística](FINE_TUNING.md#estatística)).

| Seção do artigo | O que é calculado | Código |
|---|---|---|
| Documents, votes and students | padrões de voto, documentos elegíveis e testados, exclusão por sobreposição no DBLP | saídas de `consensus/`; `training_data_summary.json`; remoção de vazamento em `training/splits_aligner.py` |
| When the majority misses a label | com que frequência o modelo discordante acerta o rótulo do benchmark; diagnóstico de embaralhamento | `evaluation/disagreement_structure.py`; o diagnóstico de permutação do voto minoritário em `scripts/` |
| What readers accept | desfechos e suporte na auditoria humana | `src/systems/human_validation_system/` |
| Can a student match votes to texts? | AUROC do pareamento dentro do bloco, cobertura, escolha em excesso | `evaluation/dissent_ranking.py` |
| What changes in classification? | entradas e saídas no top-1 e no top-2, macro-F1, ECE e Brier por estrato | `evaluation/split_vote_outcomes.py`, `training/calibration_by_agreement.py` |
| Uncertainty and status of the evidence | diferenças pareadas por fold, consolidação das sementes, Holm sobre seis testes, interação exploratória | `evaluation/paired_comparator.py`, `evaluation/seed_contrasts.py`, `evaluation/top2_interaction.py` |
| Offering a second label selectively (Appendix F) | cobertura com um segundo rótulo nos 10% dos registros de teste em que a segunda escolha é mais provável, por 1.000 registros | `evaluation/second_label_budget.py` |

Os caminhos da coluna Código são relativos a `src/systems/fine_tune_system/`, exceto os que começam com `src/` ou `scripts/`. O notebook chama esses módulos para cada semente em `SEEDS`.

## Recursos computacionais

- Anotação: uma NVIDIA A100 80 GB servindo os três modelos.
- Fine-tuning: cerca de 16 horas por execução de dez folds em Books e 18 em DBLP, com cinco folds em paralelo em uma A100 80 GB; cerca de 380 horas de GPU para as 22 execuções.
- As análises e a auditoria humana rodam em CPU.
