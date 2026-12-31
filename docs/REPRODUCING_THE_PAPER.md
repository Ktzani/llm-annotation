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

Os arquivos de experimento em `src/api/experiments/*/final_experiments/` usam `data/results` e `data/.cache`, relativos à raiz do repositório. Dentro do Docker, eles apontam para o `/app/data` montado, porque o diretório de trabalho é `/app`.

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

- Books usou as rodadas 1–7 e DBLP, as rodadas 1–10. Além da margem de erro, cada auditoria terminava após dez rodadas completas ou em 20 de dezembro de 2026, o que viesse primeiro. A aplicação não impõe esse limite.
- A amostra é uma função determinística da semente e do arquivo de consenso. Rodar a aplicação sobre o mesmo `dataset_consenso.csv` sorteia os mesmos documentos na mesma ordem.
- Os julgamentos em si não podem ser regenerados. A partir da planilha consolidada, as estimativas são recalculadas pela ação **Recalcular métricas** da aplicação. `src/notebooks/mq/validacao_apoio_pareado.ipynb` calcula a análise pareada de suporte.

## 4. Modelos estudantes

O RoBERTa-base passa por fine-tuning com validação cruzada em dez folds, treinando em nove folds e testando no décimo:
- 20 épocas, taxa de aprendizado 5e-5, weight decay 0,01;
- comprimento máximo de 256 tokens;
- tamanhos de batch 64 (treino) e 128 (avaliação).

O modelo após a 20ª época é avaliado uma única vez no fold de teste, sem seleção de checkpoint. O fold de teste mantém todos os documentos com o rótulo do benchmark, exceto os textos que também aparecem no fold de treino.

Cada execução corresponde a um arquivo em `src/api/experiments/fine_tuning/final_experiments/`. Os arquivos da semente 42 não têm sufixo de semente; os demais terminam em `_seed43` ou `_seed44`.

| Alvo | `training_mode` | Sementes | Arquivos de Books | Arquivos de DBLP |
|---|---|---|---|---|
| Majority | `aggregated` | 42, 43, 44 | `02_books_regime_majoritario*.json` | `03_dblp_regime_majoritario*.json` |
| Votes | `soft_labels` | 42, 43, 44 | `02_books_regime_soft_labels*.json` | `03_dblp_regime_soft_labels*.json` |
| Permuted | `permuted_minority` | 42, 43, 44 | `02_books_regime_minoria_permutada*.json` | `03_dblp_regime_minoria_permutada*.json` |
| Smooth | `label_smoothing` | 42 | `02_books_regime_label_smoothing.json` | `03_dblp_regime_label_smoothing.json` |
| Random | `shuffled_minority` | 42 | `02_books_regime_minoria_embaralhada.json` | `03_dblp_regime_minoria_embaralhada.json` |
| Restricted | `restricted_permuted_minority` | 42, 43, 44 | `02_books_regime_minoria_restrita*.json` | `03_dblp_regime_minoria_restrita*.json` |

São 28 execuções de dez folds cada: 22 dos cinco alvos derivados só dos votos e 6 do Restricted, que também lê o rótulo do benchmark dos textos de treino.
- Defina `dataset.specific_date` em cada arquivo com a sua execução de anotação, porque os arquivos fixam as datas do artigo.
- `export_dir` copia cada execução concluída, sem os pesos, para `data/results_corrected`. Remova-o se não precisar da cópia.
- Os outros arquivos da pasta (as execuções de AGNews e Movie Review, `sem_is`, `bio_is`, `curva_bio_is`, `perspectivismo`, `regime_perspectivista`, `regime_majoritario_x3` e os arquivos `_retomada`) são de experimentos anteriores, não deste artigo.

Cada execução grava um `predictions.csv` por fold, com as probabilidades de todas as classes. Todos os resultados dos modelos estudantes no artigo são calculados a partir desses arquivos.

## 5. Análises e testes

`src/notebooks/mq/resultados_acl.ipynb` recalcula todas as tabelas de resultados a partir das execuções salvas, em CPU, em poucos minutos:
- os arquivos de votos e de consenso;
- os folds do DBLP no Hugging Face Hub, para a exclusão por sobreposição;
- as predições dos folds;
- os mapeamentos do Permuted;
- as planilhas e os registros (ledgers) da validação humana.

Defina as pastas no topo do notebook: `RESULTS_DIR` para as execuções de fine-tuning, `VOTES_DIR` para as execuções de anotação das três coleções e `HV_DIR` para os dados da validação humana. Numa reprodução do zero, `RESULTS_DIR` e `VOTES_DIR` são ambos `data/results`. O notebook grava os CSVs em `<RESULTS_DIR>/mq/resultados_acl/`. Cada seção indica as tabelas do artigo que reproduz. A Seção 18 lista todos os números dos modelos estudantes citados no artigo, no formato do artigo (`numeros_artigo.csv`). A última célula compara as tabelas com uma cópia de referência, quando houver uma.

As análises usam o fold de teste como unidade: os contrastes são agregados pela média das sementes dentro de cada fold, e o erro padrão usa a correção de Nadeau–Bengio (veja [Estatística](FINE_TUNING.md#estatística)).

| Seção do artigo | O que é calculado | Código |
|---|---|---|
| Documents, votes and students (Table 1); Appendix A (Table 9, sobreposição no DBLP) | padrões de voto, textos elegíveis e testados, concordância de cada anotador, exclusão por sobreposição no DBLP | Seções 1–2 do notebook; remoção de vazamento em `training/splits_aligner.py` |
| When the majority misses a label (Tables 2–4) | taxa de acerto sob dois embaralhamentos, taxas de acerto por modelo discordante, a regra do DeepSeek, suporte dos avaliadores | Seções 3–4 e 15 do notebook; `scripts/minority_vote_diagnostic.py`; `evaluation/disagreement_structure.py`; `src/systems/human_validation_system/` |
| Matching dissenting labels to texts (Tables 6–7) | AUROC do pareamento dentro do bloco, cobertura, escolha em excesso, os seis testes planejados | Seções 6–7, 10–11 e 13 do notebook; `evaluation/dissent_ranking.py` |
| Changes in classification | entradas e saídas no top-1 e no top-2, macro-F1, ECE e Brier por estrato | Seções 5, 9 e 11 do notebook; `evaluation/split_vote_outcomes.py`, `training/calibration_by_agreement.py` |
| Appendices B–E | auditoria humana, cobertura, sementes, interação, resultados adicionais dos modelos estudantes | Seções 6, 9–10 e 12–15 do notebook; `evaluation/paired_comparator.py`, `evaluation/seed_contrasts.py`, `evaluation/top2_interaction.py` |
| Offering a second label selectively (Appendix F) | cobertura com um segundo rótulo nos 10% dos registros de teste em que a segunda escolha é mais provável, por 1.000 registros | Seção 16 do notebook; `evaluation/second_label_budget.py` |
| Shuffling only where the majority is right (Appendix G, Tables 21–22; linha Restricted da Tabela 6) | AUROC do pareamento do Restricted, os seus dois testes planejados com ajuste de Holm próprio, classificação no conjunto de teste completo, nos registros do teste de pareamento e onde os três modelos erram | Seção 17 do notebook |
| Números citados no texto | todos os números dos modelos estudantes das Seções 5–6, da Discussão e dos Apêndices C–G | Seção 18 do notebook |

Os caminhos da coluna Código são relativos a `src/systems/fine_tune_system/`, exceto os que começam com `src/` ou `scripts/`. O notebook chama esses módulos para cada semente em `SEEDS`.

## Recursos computacionais

- Anotação: uma NVIDIA A100 80 GB servindo os três modelos; estimativa de 21, 25 e 56 horas de GPU para Books, DBLP e AGNews.
- Fine-tuning: entre 15 h 38 min e 19 h 13 min por execução de dez folds em Books e entre 17 h 44 min e 21 h 34 min em DBLP, com cinco folds em paralelo em uma A100 80 GB; cerca de 400 horas de GPU para as 22 execuções. As seis execuções do Restricted (60 treinos, em três A100 80 GB) levaram cerca de 104 horas de GPU a mais.
- As análises e a auditoria humana rodam em CPU.
