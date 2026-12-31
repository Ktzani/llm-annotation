# Fine-tuning

O pipeline de fine-tuning treina um classificador estudante (RoBERTa-base por padrão) com as anotações das LLMs, em validação cruzada sobre os folds do dataset, e o avalia nos rótulos do benchmark de cada fold de teste. O alvo de treino pode ser o rótulo majoritário, a distribuição de votos ou um entre vários controles.

Código: `src/systems/fine_tune_system/`. Ponto de entrada: `src/run_fine_tunning.py`. Schemas: `src/api/schemas/fine_tuning/`.

## Conteúdo

- [Execução](#execução)
- [Arquivos de experimento](#arquivos-de-experimento)
- [Alvos de treino](#alvos-de-treino)
- [O que o pipeline faz](#o-que-o-pipeline-faz)
- [Saídas](#saídas)
- [Seleção de instâncias](#seleção-de-instâncias)
- [Módulos de avaliação e comparação](#módulos-de-avaliação-e-comparação)
- [Estatística](#estatística)

## Execução

O fine-tuning precisa de CUDA; a validação cruzada se recusa a começar sem ela.

Script: defina `job` em `src/run_fine_tunning.py` com um arquivo de `src/api/experiments/fine_tuning/`, sem o `.json`, e rode:

```python
job = "final_experiments/02_books_regime_soft_labels_seed43"
```

```bash
poetry run python -m src.run_fine_tunning
```

API: `POST /fine-tuning/` com o mesmo JSON. O job entra na mesma fila das anotações e espera os jobs que estiverem à frente, já que os jobs rodam um de cada vez (veja [API](API.md#fila-de-jobs)). Antes de começar, o worker descarrega da memória da GPU os modelos do Ollama que estiverem carregados. O treino roda em um processo filho do worker, e `POST /fine-tuning/{id}/cancel` encerra esse processo e libera a GPU.

## Arquivos de experimento

```json
{
  "dataset": {
    "dataset_name": "books",
    "cache_dir": "data/.cache",
    "results_dir": "data/results",
    "specific_date": "2026-09-13_07-19-54"
  },
  "model_name": "roberta-base",
  "run_type": "cross-validation",
  "training_mode": "soft_labels",
  "hyperparams": {
    "learning_rate": 5e-05, "num_epochs": 20, "train_batch_size": 64, "eval_batch_size": 128,
    "weight_decay": 0.01, "max_length": 256, "seed": 43
  },
  "instance_selection": {"enabled": false},
  "max_parallel_folds": 5,
  "run_name": "roberta-base_regime-soft-labels_seed43"
}
```

| Chave | Significado |
|---|---|
| `dataset.specific_date` | pasta da execução de anotação cujo consenso é usado; `"latest"` pega a modificada mais recentemente, então fixe a data |
| `model_name` | qualquer checkpoint de classificação de sequências do Hugging Face |
| `run_type` | `cross-validation` (todos os folds) ou `single` (um teste rápido) |
| `training_mode` | o alvo de treino; veja abaixo |
| `hyperparams` | taxa de aprendizado, épocas, tamanhos de batch, weight decay, comprimento máximo, semente |
| `instance_selection` | BiO-IS opcional antes do treino. **Vem ativado por padrão no schema**: defina `"enabled": false`, a menos que queira usá-lo |
| `max_parallel_folds` | folds treinados ao mesmo tempo, como processos separados na mesma GPU |
| `run_name` | nome da pasta de saída |
| `resume_from` | uma pasta de execução existente, para retomar a partir dos últimos checkpoints |
| `export_dir` | pasta opcional para onde cada execução concluída é copiada sem os pesos (`final_model/` e checkpoints), mantendo `<dataset>/<date>/finetuning/vN_<run_name>/`; com `RESULTS_REMOTE` definido, a cópia também é enviada para lá com o rclone (veja [Implantação](DEPLOYMENT.md#transferindo-dados-de-e-para-um-servidor)) |

Padrões do schema: taxa de aprendizado 5e-5, 20 épocas, tamanhos de batch 32 e 64, weight decay 0,01, comprimento máximo 256, semente 42, 4 folds em paralelo. O artigo usa tamanhos de batch 64 e 128 e 5 folds em paralelo.

## Alvos de treino

| `training_mode` | Nome no artigo | Alvo de cada texto de treino |
|---|---|---|
| `aggregated` | Majority | o rótulo majoritário (`resolved_annotation`) |
| `soft_labels` | Votes | a distribuição dos votos válidos, por exemplo 2/3 e 1/3 em um voto dividido |
| `label_smoothing` | Smooth | votos divididos: 2/3 na classe majoritária e o 1/3 restante repartido igualmente entre as outras classes |
| `shuffled_minority` | Random | votos divididos: o 1/3 vai para uma classe aleatória diferente da majoritária, sorteada por texto |
| `permuted_minority` | Permuted | votos divididos: os rótulos discordantes são permutados entre os textos de treino do mesmo bloco (mesmo rótulo majoritário e mesmo modelo discordante), dentro de cada fold |
| `restricted_permuted_minority` | Restricted | a permutação do Permuted, só entre os votos divididos cujo rótulo majoritário é o rótulo do benchmark do texto; os demais textos mantêm os votos. É o único alvo que lê o rótulo do benchmark dos textos de treino |
| `aggregated_replicated` | fora do artigo | o rótulo majoritário repetido três vezes, para igualar o tamanho de `perspectivism` |
| `perspectivism` | fora do artigo | uma linha de treino por voto de modelo |

- Textos unânimes mantêm um alvo one-hot em todos os regimes.
- Alvos suaves (soft) são treinados com entropia cruzada contra a distribuição-alvo (`SoftLabelTrainer`). Alvos rígidos (hard) usam a loss padrão do Hugging Face.
- Os sorteios usam a semente da execução: no Random, por texto; no Permuted e no Restricted, por fold e bloco. Os mapeamentos ficam salvos na pasta da execução (`shuffled_minority_mapping.csv`, `permuted_minority_mapping/fold_k.csv`, `restricted_permuted_minority_mapping/fold_k.csv`).

O código que monta esses alvos fica em `src/systems/llm_annotation_system/soft_labels/`.

## O que o pipeline faz

`FineTuningPipeline.run()` (`pipeline.py`):

1. Carrega `consensus/dataset_consenso.csv` da execução de anotação e o calcula se ele não existir.
2. Remove os textos com algum voto inválido, os textos de `consensus/problematic_cases.csv` e, no Majority, os textos com maioria inválida. No artigo, sobram 32.617 textos elegíveis para treino em Books e 36.868 em DBLP.
3. Carrega os folds (`train_fold_k`, `test_fold_k`) até faltar um.
4. Aplica a seleção de instâncias, se estiver ativada, e confere se o disco tem espaço para o pico do treino (30 GiB, descontando o que uma execução retomada já gravou).
5. Para cada fold:
   - o conjunto de treino são os textos anotados elegíveis do fold de treino, com alvos derivados das LLMs;
   - o conjunto de teste é o fold de teste completo, com os **rótulos do benchmark**, incluindo textos com votos inválidos ou todos diferentes;
   - todo texto de teste cujo `text_id` também aparece no conjunto de treino é removido;
   - o modelo é treinado por `num_epochs` épocas e o modelo da última época é avaliado no conjunto de teste.
6. Calcula as métricas por estrato de concordância, salva os resultados e apaga os pesos dos checkpoints; os pesos finais de cada fold ficam em `final_model/`.

Dentro de um mesmo fold e semente, todos os alvos compartilham o checkpoint inicial, os documentos e os hiperparâmetros. A semente é definida antes de o modelo ser criado (inicialização da cabeça de classificação), é a seed do Trainer (ordem dos dados e dropout) e define os sorteios do Random, do Permuted e do Restricted. Cada fold registra o hash da sua cabeça de classificação inicial em `init_head_sha256.txt`. Os folds são fixos, definidos pelo dataset.

## Saídas

`<results_dir>/<dataset>/<date>/finetuning/v<N>_<run_name>/`, onde N cresce a cada execução sobre a mesma anotação, por exemplo `v14_roberta-base_regime-soft-labels_seed43`:

- `config.json`: a requisição completa.
- `training_data_summary.json`: textos anotados e mantidos.
- `<model>[_<training_mode>]_fine_tuning_results.json`:
  - por fold, `eval_accuracy`, `eval_f1_macro`, `eval_ece`, `eval_brier` e `eval_loss` do conjunto de teste;
  - `cv`, com média e desvio padrão;
  - `calibration_by_agreement`.
- `calibration_by_agreement.json`: macro-F1, acurácia, ECE e Brier por fold nos estratos `3x0`, `2x1`, `1x1x1` e `voto_invalido`.
- `<model>/fold_<k>/predictions.csv`: uma linha por texto de teste, com `text_id`, `label` (rótulo do benchmark), `prob_0` … `prob_{K-1}` e `logit_0` … `logit_{K-1}`.
- `<model>/fold_<k>/final_model/`: os pesos finais.
- `<model>/fold_<k>/trainer_state.json`: o log do treino.
- `<model>/fold_<k>/train_targets.csv`: o alvo de treino de cada linha (`text_id`, `target`).
- `<model>/fold_<k>/init_head_sha256.txt`: hash da cabeça de classificação na inicialização.
- `pipeline.log`: o log da execução.
- Os mapeamentos do Random, do Permuted e do Restricted, quando se aplicam.

Sem `run_name`, a pasta se chama `<model>_<training_mode>[_<selection method>][_single]`.

## Seleção de instâncias

Com `instance_selection.enabled`, o BiO-IS filtra cada fold de treino antes do treino (veja [Anotação](ANNOTATION.md#seleção-de-instâncias-bio-is)). `instance_selection.sweep` (`{"param": "beta", "values": [...]}`) treina um modelo por valor e grava `curve.csv`.

## Módulos de avaliação e comparação

`src/systems/fine_tune_system/evaluation/`:

| Módulo | Função |
|---|---|
| `regime_comparison.py` | encontra as execuções de cada alvo para um dataset e uma semente (`locate_runs`: o maior `vN` por alvo, com a semente lida do `config.json`) e as compara pareadas por fold |
| `paired_comparator.py` | estatística pareada (veja abaixo) |
| `seed_contrasts.py` | contrastes entre alvos por semente e fold, consolidados pela média das sementes dentro de cada fold |
| `split_vote_outcomes.py` | top-1, top-2 e probabilidades nos textos de teste com voto dividido, agrupados conforme o rótulo do benchmark seja o majoritário, o discordante ou nenhum dos dois |
| `dissent_ranking.py` | o teste de pareamento dentro do bloco: AUROC de log p(c) − log p(c′) entre textos cujos rótulos discordantes diferem, dentro de blocos com o mesmo rótulo majoritário e o mesmo modelo discordante |
| `top2_interaction.py` | interação exploratória no top-2 entre grupos |
| `disagreement_structure.py` | maioria, minoria, modelo discordante e estrato de cada texto |
| `supervision_comparison.py` | rótulos do benchmark versus rótulos das LLMs, com e sem BiO-IS |

`src/systems/fine_tune_system/training/calibration.py` define o ECE (15 bins de mesma largura sobre a maior probabilidade) e o Brier score multiclasse.

## Estatística

O fold de teste é a unidade de análise.

- **Diferença pareada:** os alvos são comparados nos mesmos textos de teste dentro de cada semente e fold. Tira-se a média das sementes dentro de cada fold, e as dez diferenças por fold formam a amostra.
- **Teste t corrigido:** o erro padrão usa a correção de Nadeau–Bengio para conjuntos de treino sobrepostos, s·√(1/10 + 1/9), com nove graus de liberdade (`PairedSystemComparator.corrected_diff`).
- **Multiplicidade:** Bonferroni e Benjamini–Hochberg estão disponíveis no `PairedSystemComparator`. O artigo aplica Holm aos seus seis testes planejados e, nos contrastes exploratórios, intervalos ajustados por Bonferroni entre as duas coleções; ambos são calculados em `src/notebooks/mq/resultados_acl.ipynb`.
