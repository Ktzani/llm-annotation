# Relatório de resultados: RQ3, erros criados pelo filtro de classes (Books e DBLP)

> **Finalidade:** separar, entre os erros da anotação com restrição do espaço de rótulos, os que o filtro de classes de fato cria.
> Corrige a leitura da frase do artigo "o erro atribuível exclusivamente ao filtro de classes responde por 10% a 11% do total de erros".
> Esta análise também está na §4.3b de [relatorio_resultados_rq1_rq3.md](relatorio_resultados_rq1_rq3.md), com o mesmo conteúdo.
> Os demais números da RQ3 não mudam. As referências a §4.2 e §4.3 abaixo são do relatório RQ1–RQ3.

## Fontes

As mesmas da §4 do relatório RQ1–RQ3:
- **Anotação restrita:** `books/two_phase/2026-09-18_17-03-05` e `dblp/two_phase/2026-09-18_17-03-44` (`fold_*/filtered/`).
- **Anotação sem restrição:** a da rodada final (`books/2026-09-13_07-19-54`, `dblp/2026-09-13_18-46-30`), cruzada por `text_id`.
- **Candidatas Top-3:** reconstruídas com `CandidateRebuilder` ([confusability.py](../../systems/class_filter_system/validation/confusability.py)), validadas contra o recall@3 salvo em cada fold.
- **Código novo:** `FilterErrorBreakdown`, no mesmo arquivo, classifica cada texto pareado nos grupos abaixo e conta por fold.

## Erros criados pelo filtro (contagem pareada)

<sub>Fonte: [resultados_rq1_rq3.ipynb](resultados_rq1_rq3.ipynb), célula "RQ3 — erros criados pelo filtro (contagem pareada)", que grava `data/results/mq/resultados_rq1_rq3/rq3_erros_novos.csv` (linhas por fold, soma dos folds e média com IC 95%). Notebook reexecutado em 2026-12-11; as demais saídas ficaram idênticas.</sub>

A última coluna da §4.3 soma **todos** os erros da anotação restrita com y∉Top-3. Só que boa parte desses textos a anotação sem restrição já errava. Para separar o erro que o filtro de fato cria, cada texto do held-out é pareado com a anotação sem restrição do mesmo texto. O pareamento é o da §4.2: em cada fold, entram só os textos válidos nas duas condições, com a mesma convenção de inválidas do consenso. Cada texto cai em um grupo:

| Grupo | y ∈ Top-3? | Sem restrição | Com restrição |
|---|---|---|---|
| A. Erro novo do filtro | não | acerto | erro (forçado) |
| B. Erro preexistente fora das candidatas | não | erro | erro |
| C1. Erro com a classe visível, que a sem restrição acertava | sim | acerto | erro |
| C2. Erro com a classe visível, que a sem restrição também errava | sim | erro | erro |
| D. Acerto da restrita | sim | qualquer | acerto |

**Leitura das colunas:**
- Contagens: média por fold. O held-out tem cerca de 6.050 textos em Books e 6.850 em DBLP.
- Frações: média entre folds, com IC 95% (t de Student).
- "/ erros": divide pelos erros da restrita nos textos pareados.
- "/ textos do held-out": divide pelo held-out inteiro, incluindo os textos inválidos em alguma condição.

Erros com a classe correta fora das candidatas (y∉Top-3):

| Dataset | Sistema | Erros da restrita | A: erro novo do filtro | B: erro preexistente | A + B | (A + B) / erros (= §4.3) | A / erros da restrita (IC 95%) | A / textos do held-out (IC 95%) |
|---|---|---|---|---|---|---|---|---|
| Books | DeepSeek-R1 | 2.048,5 | 55,1 | 121,8 | 176,9 | 8,6% | **2,7%** [2,5; 2,9] | 0,91% [0,86; 0,97] |
| Books | Qwen3 | 1.628,7 | 63,7 | 120,5 | 184,2 | 11,3% | **3,9%** [3,7; 4,2] | 1,05% [0,98; 1,13] |
| Books | Llama 3.1 | 1.601,8 | 51,7 | 108,7 | 160,4 | 10,0% | **3,2%** [3,0; 3,4] | 0,85% [0,80; 0,91] |
| Books | Consenso (voto) | 1.544,4 | 52,9 | 105,6 | 158,5 | 10,3% | **3,4%** [3,3; 3,6] | 0,87% [0,84; 0,91] |
| DBLP | DeepSeek-R1 | 2.540,3 | 38,4 | 179,2 | 217,6 | 8,6% | **1,5%** [1,4; 1,6] | 0,56% [0,52; 0,60] |
| DBLP | Qwen3 | 2.435,8 | 41,7 | 178,8 | 220,5 | 9,1% | **1,7%** [1,6; 1,8] | 0,61% [0,57; 0,65] |
| DBLP | Llama 3.1 | 2.184,4 | 43,1 | 165,8 | 208,9 | 9,6% | **2,0%** [1,8; 2,2] | 0,63% [0,57; 0,69] |
| DBLP | Consenso (voto) | 2.162,0 | 38,2 | 164,1 | 202,3 | 9,4% | **1,8%** [1,6; 1,9] | 0,56% [0,52; 0,60] |

Erros com a classe correta visível (y∈Top-3) e erros que a restrição corrige:

| Dataset | Sistema | C1: sem restrição acertava | C2: errava nos dois | C1 / erros da restrita (IC 95%) | Erros criados (A + C1) / textos do held-out (IC 95%) | Corrigidos pela restrição | Corrigidos / textos do held-out (IC 95%) |
|---|---|---|---|---|---|---|---|
| Books | DeepSeek-R1 | 460,6 | 1.411,0 | 22,5% [22,0; 22,9] | 8,53% [8,36; 8,70] | 748,4 | 12,38% [12,13; 12,62] |
| Books | Qwen3 | 247,3 | 1.197,2 | 15,2% [14,6; 15,7] | 5,14% [5,01; 5,28] | 398,5 | 6,59% [6,42; 6,76] |
| Books | Llama 3.1 | 270,3 | 1.171,1 | 16,9% [16,1; 17,6] | 5,32% [5,10; 5,55] | 387,6 | 6,41% [6,24; 6,58] |
| Books | Consenso (voto) | 221,0 | 1.164,9 | 14,3% [13,9; 14,7] | 4,53% [4,44; 4,62] | 357,5 | 5,91% [5,76; 6,06] |
| DBLP | DeepSeek-R1 | 456,2 | 1.866,5 | 18,0% [17,4; 18,5] | 7,22% [6,98; 7,46] | 600,7 | 8,77% [8,52; 9,01] |
| DBLP | Qwen3 | 253,2 | 1.962,1 | 10,4% [9,9; 10,9] | 4,30% [4,13; 4,48] | 379,7 | 5,54% [5,36; 5,72] |
| DBLP | Llama 3.1 | 166,9 | 1.808,6 | 7,6% [7,4; 7,9] | 3,07% [2,98; 3,15] | 632,8 | 9,24% [8,99; 9,49] |
| DBLP | Consenso (voto) | 218,1 | 1.741,6 | 10,1% [9,7; 10,5] | 3,74% [3,61; 3,88] | 369,1 | 5,39% [5,18; 5,59] |

**Conferências** (asserções na célula):
- A + B + C + D é igual ao número de textos pareados nos 10 folds dos 8 sistemas.
- A anotação restrita nunca acerta um texto com y∉Top-3. Isso é esperado, porque uma resposta fora das candidatas vira -1.
- Somando os folds, (A + B) / erros reproduz a última coluna da §4.3.
- Fold a fold, (corrigidos − A − C1) / textos pareados reproduz o Δ Acc da §4.2.

**Leitura:**
- **Frase para o texto:** "O filtro de classes cria 3,4% dos erros da anotação restrita em Books e 1,8% em DBLP (textos que a anotação sem restrição acertava). Os demais erros com y∉Top-3 já existiam sem a restrição." Esses são os valores do consenso e confirmam a estimativa feita a partir das taxas agregadas.
- **Erros com y∉Top-3:** só um terço deles é novo em Books (52,9 de 158,5) e um quinto em DBLP (38,2 de 202,3). O resto a anotação sem restrição já errava. Por isso os 9% a 11% da última coluna da §4.3 não medem o erro criado pelo filtro: medem todos os erros com y∉Top-3.
- **Erros com a classe visível:** a restrição também cria erros onde a classe correta está à vista. No consenso, C1 responde por 14,3% (Books) e 10,1% (DBLP) dos erros da restrita, cerca de 4 a 6 vezes o grupo A.
- **Balanço:** somando A e C1, a restrição cria erros em 4,53% (Books) e 3,74% (DBLP) dos textos do held-out, e corrige 5,91% e 5,39%. O saldo é o ganho da §4.2: +1,4 e +1,7 pp de acurácia. A pequena diferença para o Δ Acc vem só do denominador (held-out inteiro × textos pareados).
- **Por modelo:** o grupo A fica entre 2,7% e 3,9% dos erros em Books e entre 1,5% e 2,0% em DBLP. O DeepSeek-R1 é o modelo cuja resposta mais muda com a restrição: tem o maior C1 (22,5% e 18,0% dos erros) e também o maior número de correções em Books (12,38% dos textos).
