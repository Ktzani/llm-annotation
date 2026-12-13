# Tamanho do conjunto de treino por fold (apêndice)

Contagem por fold dos documentos de treino e de teste nos dois lados da comparação da RQ1: treino com os rótulos humanos do benchmark × treino com o consenso das LLMs. Nenhum resultado existente foi alterado; só contagem.

**Fontes**

- Execuções sem filtro, as mesmas da RQ1: `movie_review/2026-09-24_12-48-42` e `agnews/2026-10-08_02-20-35` (`v1_roberta-base`), `books/2026-09-13_07-19-54` e `dblp/2026-09-13_18-46-30` (`v1_roberta-base_aggregated`).
- CSV: `data/results/mq/resultados_rq1_rq3/tamanho_treino_por_fold.csv`.

**Como foi contado**

- **Treino humano / teste:** nº de linhas de `train_fold_k` / `test_fold_k` das partições do benchmark (Cunha et al.).
- **Treino LLM:** a v1 não salvou esse número; ele foi refeito com o mesmo carregamento da execução. Do consenso saem os textos em que a maioria votou inválido (-1) e os casos problemáticos, isto é, sem maioria: as três LLMs votaram diferente, contando -1 como voto. O restante é cruzado com `train_fold_k`.
- **Teste LLM:** o teste que a v1 de fato avaliou, depois da checagem de vazamento do pipeline (tira do teste os textos que também estão no treino do fold).
- **Conferência:** nos 35 folds, a contagem bate com o registro dos checkpoints da v1. Os passos por época batem com ⌈treino LLM / 64⌉, e o nº de exemplos avaliados bate com o teste LLM.

## Resumo por dataset

| Dataset | Folds | Treino humano | Treino LLM | Removidos | % removido (mín.–máx.) | Teste igual ao benchmark? |
|---|---|---|---|---|---|---|
| Movie Review | 10 | 9.595–9.596 | 9.573–9.578 | 18–23 | 0,19–0,24 | sim, em todos os folds |
| AGNews | 5 | 102.080 | 101.801–101.810 | 270–279 | 0,26–0,27 | sim, em todos os folds |
| Books | 10 | 30.234–30.235 | 29.498–29.519 | 716–737 | 2,37–2,44 | sim, em todos os folds |
| DBLP | 10 | 34.315–34.316 | 33.291–33.320 | 995–1.024 | 2,90–2,98 | não: 6 a 17 textos a menos por fold |

## Leitura

- O treino LLM perde 0,2% (Movie Review), 0,3% (AGNews), 2,4% (Books) e 2,9% a 3,0% (DBLP) dos documentos do treino humano. A variação entre folds é de no máximo 0,08 ponto percentual.
- O teste é o mesmo fold do benchmark nos dois lados em Movie Review, AGNews e Books.
- No DBLP, o benchmark tem textos repetidos entre treino e teste do mesmo fold. A checagem de vazamento tira esses textos do teste da execução LLM: são 6 a 17 por fold, 118 no total (0,2% a 0,4% do teste).
- No DBLP, cada `train_fold_k` também tem 58 a 68 linhas com texto repetido dentro do próprio fold. O treino LLM guarda uma linha por texto, então essas repetições entram em "Removidos" sem terem sido tiradas pela anotação.

## Por fold

| Dataset | Fold | Treino humano | Treino LLM | Removidos | % removido | Teste | Teste LLM |
|---|---|---|---|---|---|---|---|
| Movie Review | 0 | 9.595 | 9.575 | 20 | 0,21 | 1.067 | 1.067 |
| Movie Review | 1 | 9.595 | 9.574 | 21 | 0,22 | 1.067 | 1.067 |
| Movie Review | 2 | 9.596 | 9.574 | 22 | 0,23 | 1.066 | 1.066 |
| Movie Review | 3 | 9.596 | 9.575 | 21 | 0,22 | 1.066 | 1.066 |
| Movie Review | 4 | 9.596 | 9.575 | 21 | 0,22 | 1.066 | 1.066 |
| Movie Review | 5 | 9.596 | 9.578 | 18 | 0,19 | 1.066 | 1.066 |
| Movie Review | 6 | 9.596 | 9.573 | 23 | 0,24 | 1.066 | 1.066 |
| Movie Review | 7 | 9.596 | 9.574 | 22 | 0,23 | 1.066 | 1.066 |
| Movie Review | 8 | 9.596 | 9.577 | 19 | 0,20 | 1.066 | 1.066 |
| Movie Review | 9 | 9.596 | 9.576 | 20 | 0,21 | 1.066 | 1.066 |
| AGNews | 0 | 102.080 | 101.801 | 279 | 0,27 | 25.520 | 25.520 |
| AGNews | 1 | 102.080 | 101.803 | 277 | 0,27 | 25.520 | 25.520 |
| AGNews | 2 | 102.080 | 101.809 | 271 | 0,27 | 25.520 | 25.520 |
| AGNews | 3 | 102.080 | 101.802 | 278 | 0,27 | 25.520 | 25.520 |
| AGNews | 4 | 102.080 | 101.810 | 270 | 0,26 | 25.520 | 25.520 |
| Books | 0 | 30.234 | 29.515 | 719 | 2,38 | 3.360 | 3.360 |
| Books | 1 | 30.234 | 29.507 | 727 | 2,40 | 3.360 | 3.360 |
| Books | 2 | 30.234 | 29.514 | 720 | 2,38 | 3.360 | 3.360 |
| Books | 3 | 30.234 | 29.499 | 735 | 2,43 | 3.360 | 3.360 |
| Books | 4 | 30.235 | 29.503 | 732 | 2,42 | 3.359 | 3.359 |
| Books | 5 | 30.235 | 29.519 | 716 | 2,37 | 3.359 | 3.359 |
| Books | 6 | 30.235 | 29.498 | 737 | 2,44 | 3.359 | 3.359 |
| Books | 7 | 30.235 | 29.498 | 737 | 2,44 | 3.359 | 3.359 |
| Books | 8 | 30.235 | 29.509 | 726 | 2,40 | 3.359 | 3.359 |
| Books | 9 | 30.235 | 29.503 | 732 | 2,42 | 3.359 | 3.359 |
| DBLP | 0 | 34.315 | 33.319 | 996 | 2,90 | 3.813 | 3.799 |
| DBLP | 1 | 34.315 | 33.308 | 1.007 | 2,93 | 3.813 | 3.800 |
| DBLP | 2 | 34.315 | 33.291 | 1.024 | 2,98 | 3.813 | 3.807 |
| DBLP | 3 | 34.315 | 33.320 | 995 | 2,90 | 3.813 | 3.803 |
| DBLP | 4 | 34.315 | 33.303 | 1.012 | 2,95 | 3.813 | 3.799 |
| DBLP | 5 | 34.315 | 33.297 | 1.018 | 2,97 | 3.813 | 3.798 |
| DBLP | 6 | 34.315 | 33.304 | 1.011 | 2,95 | 3.813 | 3.796 |
| DBLP | 7 | 34.315 | 33.295 | 1.020 | 2,97 | 3.813 | 3.805 |
| DBLP | 8 | 34.316 | 33.301 | 1.015 | 2,96 | 3.812 | 3.801 |
| DBLP | 9 | 34.316 | 33.311 | 1.005 | 2,93 | 3.812 | 3.802 |
