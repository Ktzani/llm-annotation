# Relatório de resultados: RQ6 (consolidar ou preservar a divergência?)

> **RQ6.** A divergência entre anotadores deve ser consolidada em um único rótulo ou preservada no treinamento?
>
> **Finalidade:** reunir os números para escrever a seção da RQ6 do artigo.
> **Reprodução:** [resultados_rq6.ipynb](resultados_rq6.ipynb) (executado em 2026-12-10). Saídas em
> `data/results_new/mq/resultados_rq6/` (JSON + um CSV por tabela) e figura em [figuras/rq6_f1_ece.png](figuras/rq6_f1_ece.png).
> **De onde vem cada número:** toda tabela abaixo traz, logo acima, o nome da saída que a gera na seção 6 do notebook
> (`notebook §6: <nome>`); as mesmas tabelas ficam em `tabelas_relatorio.json`. Os números citados no texto saem dessas tabelas.

## 0. Fontes e convenções

### 0.1 Regimes comparados

| Regime | `training_mode` | Alvo nos 3x0 | Alvo nos 2x1 | Linhas por texto |
|---|---|---|---|---|
| Voto majoritário | `aggregated` | 1,0 na majoritária | 1,0 na majoritária | 1 |
| Majoritário ×3 | `aggregated_replicated` | 1,0 na majoritária | 1,0 na majoritária | 3 (cópias) |
| Perspectivista | `perspectivism` | uma linha por LLM, as 3 na mesma classe | 2 linhas na majoritária e 1 na minoritária | 3 |
| Soft labels (distribuição dos votos) | `soft_labels` | 1,0 na majoritária | 0,67 na majoritária e 0,33 na minoritária | 1 |
| Label smoothing (controle) | `label_smoothing` | 1,0 na majoritária | 0,67 na majoritária e 0,33/(K−1) em cada outra classe | 1 |
| Minoria embaralhada (controle) | `shuffled_minority` | 1,0 na majoritária | 0,67 na majoritária e 0,33 numa classe sorteada ≠ majoritária | 1 |

- Os quatro regimes com alvo em distribuição (perspectivista, soft labels e os dois controles) têm **o mesmo alvo nos 3x0**. Soft labels e os dois controles diferem **apenas nos 2x1**, e só na classe que recebe os 0,33.
- Hiperparâmetros iguais em todos: RoBERTa-base, lr 5e-5, 20 épocas, batch 64, max_length 256, seed 42, validação cruzada com os folds do benchmark (10 folds; 5 no AGNews).
- Execuções usadas (a última concluída de cada regime, na pasta da anotação da rodada final):

<sub>notebook §6: `execucoes`</sub>

| Dataset | Anotação | Majoritário | Majoritário ×3 | Perspectivista | Soft labels | Label smoothing | Minoria embaralhada |
|---|---|---|---|---|---|---|---|
| Movie Review | `2026-09-24_12-48-42` | `v1_roberta-base` | `v6_roberta-base_regime-majoritario-x3` | — | `v7_roberta-base_regime-soft-labels` | — | — |
| AGNews | `2026-10-08_02-20-35` | `v1_roberta-base` | `v5_roberta-base_regime-majoritario-x3` | `v4_roberta-base_perspectivism` | `v6_roberta-base_regime-soft-labels` | `v7_roberta-base_regime-label-smoothing` | `v8_roberta-base_regime-minoria-embaralhada` |
| Books | `2026-09-13_07-19-54` | `v1_roberta-base_aggregated` | `v5_roberta-base_regime-majoritario-x3` | `v3_roberta-base_perspectivism` | `v6_roberta-base_regime-soft-labels` | `v8_roberta-base_regime-label-smoothing` | `v9_roberta-base_regime-minoria-embaralhada` |
| DBLP | `2026-09-13_18-46-30` | `v1_roberta-base_aggregated` | `v5_roberta-base_regime-majoritario-x3` | `v3_roberta-base_perspectivism` | `v6_roberta-base_regime-soft-labels` | `v7_roberta-base_regime-label-smoothing` | `v8_roberta-base_regime-minoria-embaralhada` |

### 0.2 Treino e teste

Em cada fold do benchmark, o treino são os demais folds (9; 4 no AGNews) e o teste é o próprio fold. Os dois são tratados de forma diferente:

| | Treino | Teste |
|---|---|---|
| Textos | os do treino do fold, **menos** os 1x1x1 e os textos em que alguma LLM deu resposta inválida | o fold de teste **inteiro**: nenhum texto sai por causa das LLMs |
| Rótulo | o das LLMs, na forma de cada regime (§0.1) | o benchmark label (anotação humana) |
| Igual entre os regimes? | sim, exceto no majoritário (§0.4) | sim, fold a fold, em todos os regimes |

- **O treino pode ter menos textos; o teste, não.** Os textos que saem do treino continuam no teste, com o rótulo humano, e entram em todas as métricas. Todos os regimes são, portanto, avaliados nos mesmos textos e com os mesmos rótulos.

<sub>notebook §6: `treino_teste`</sub>

| Dataset | Textos anotados | Saem do treino: 1x1x1 | Saem do treino: alguma resposta inválida | Treino | Teste (todos os folds, todos os regimes) |
|---|---|---|---|---|---|
| Movie Review | 10.662 | 0 | 107 | 10.555 (99,0%) | 10.662 |
| AGNews | 127.600 | 318 | 283 | 126.999 (99,5%) | 127.600 |
| Books | 33.594 | 766 | 211 | 32.617 (97,1%) | 33.594 |
| DBLP | 38.053 | 1.024 | 161 | 36.868 (96,9%) | 38.010 |

- Contagens somando todos os folds.[^dblp-repetidos]
- No Movie Review, com 2 classes, três respostas diferentes só acontecem com uma resposta inválida; esses textos estão na coluna "alguma resposta inválida".
- O majoritário (`v1_*`) manteve no treino, entre os textos com alguma resposta inválida, os que têm maioria válida: 85, 262, 168 e 131 (§0.4).

Composição do treino por padrão de concordância e alvos de controle nos 2x1:

<sub>notebook §6: `composicao`</sub>

| Dataset | Classes | Textos no treino | 3x0 | 2x1 | Label smoothing: massa em cada outra classe | Minoria embaralhada: sorteada = minoria real (acaso) |
|---|---|---|---|---|---|---|
| Movie Review | 2 | 10.555 | 9.400 | 1.155 (10,9%) | não se aplica | não se aplica |
| AGNews | 4 | 126.999 | 114.596 | 12.403 (9,8%) | 0,111 | 33,5% (33,3%) |
| Books | 8 | 32.617 | 23.007 | 9.610 (29,5%) | 0,048 | 14,6% (14,3%) |
| DBLP | 10 | 36.868 | 25.823 | 11.045 (30,0%) | 0,037 | 11,2% (11,1%) |

- Perspectivista e majoritário ×3 têm 3 linhas por texto: 31.665 (Movie Review), 380.997 (AGNews), 97.851 (Books) e 110.604 (DBLP).
- **Minoria embaralhada:** a classe sorteada coincidiu com a minoria real numa fração igual à do acaso nos três datasets, como esperado de um sorteio sem tratamento especial. O mapeamento texto → classe sorteada está em `shuffled_minority_mapping.csv` de cada execução.

### 0.3 Métricas e teste estatístico

- **Desempenho:** macro-F1 e acurácia, em pp, contra os benchmark labels do fold de teste.
- **Calibração:** ECE sobre a confiança máxima (15 faixas de mesma largura, em pp) e Brier multiclasse (Σₖ (pₖ − yₖ)², de 0 a 2). Para os dois, menor é melhor.
- **Estratos 3x0 e 2x1:** o padrão de concordância das três LLMs **no próprio texto de teste**. As LLMs anotaram o dataset inteiro, então todo texto de teste tem os três votos. Os textos 1x1x1 e com voto inválido entram nas métricas gerais, mas não são analisados à parte.
- **Comparação pareada por fold**, mesmo método das RQ1–RQ3: dᵢ = Aᵢ − Bᵢ em cada fold, conclusão pelo IC 95% (t de Student) da média de dᵢ, e t pareado com Bonferroni e Benjamini-Hochberg.
  - **Uma família de correção por contraste e métrica**, com m = número de datasets em que o contraste existe (m = 4 quando inclui o Movie Review, m = 3 quando não).
  - Convenção: Δ = A − B. Em ECE e Brier, Δ negativo ⇒ A melhor.
  - Nas tabelas compactas: **negrito** = significativo com Bonferroni (p < 0,05); **†** = o IC 95% exclui o 0, mas o efeito não resiste a Bonferroni. O p mostrado é o de Bonferroni. O IC ajustado por Bonferroni e o p de BH de cada linha estão em `paired.csv`.

### 0.4 Lacunas nas execuções (importante para o texto)

1. **Voto majoritário = execuções "sem filtro" da RQ1** (`v1_*`). Elas foram feitas antes de a RQ6 entrar no pipeline, e por isso:
   - **não salvaram as probabilidades do teste.** Não há ECE, Brier, métricas por estrato nem a análise da §3 para o majoritário. **A referência de alvo duro para calibração é o majoritário ×3**, que tem exatamente o mesmo alvo, repetido três vezes;
   - **mantiveram no treino os textos em que uma LLM deu resposta inválida, mas as outras duas concordaram.** O rótulo desses textos é o majoritário, que é válido. Na época, o pipeline só tirava os 1x1x1; a remoção desses textos (`remove_invalid_vote_instances`) entrou no código em 2026-10-08 (commit `82a57e2`), depois das execuções `v1_*`.
     - São 85, 262, 168 e 131 textos a mais (Movie Review, AGNews, Books e DBLP; de 0,21% a 0,80%), quase todos com resposta inválida do DeepSeek-R1. É a mesma ressalva da §3.6 do relatório das RQ1–RQ3.
     - Os checkpoints confirmam: no fold 0, as `v1_*` têm mais passos por época (batch 64) que os soft labels, que já saem com a remoção. São 150 contra 149 (Movie Review), 1.591 contra 1.588 (AGNews), 462 contra 459 (Books) e 521 contra 519 (DBLP), o que é compatível com esses textos a mais.
     - **O teste não muda** (§0.2): a `v1_*` foi avaliada nos mesmos textos que os demais regimes, fold a fold. A diferença está só no treino, e a favor do majoritário (mais textos); ela não favorece os regimes que preservam a divergência.
   - Em macro-F1, o ×3 é equivalente ao majoritário em AGNews, Books e DBLP e fica 0,44 pp abaixo no Movie Review (§1.2). Ele é, portanto, um substituto razoável do majoritário, mas não idêntico: com 3 cópias, cada época dá três vezes mais passos de gradiente.
2. **Movie Review:**
   - os dois controles **não se aplicam**: com 2 classes só existe uma classe não majoritária, e os dois alvos ficam idênticos aos soft labels;
   - **o perspectivista não está em `data/results_new`** (a pasta `v5_roberta-base_perspectivism` está vazia). Existe uma execução anterior à RQ6 em `data/results/movie_review/2026-09-24_12-48-42/finetuning/v3_roberta-base_perspectivism` (macro-F1 89,04, sem calibração), que não foi usada.

## Resumo geral

Média entre os folds e, entre parênteses, a meia-largura do IC 95% (t de Student). "—" = regime não executado ou não aplicável (§0.4).

**Macro-F1 (%)**

<sub>notebook §6: `f1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Benchmark | 89,04 (0,67) | 94,26 (0,28) | 87,21 (0,58) | 81,44 (0,53) |
| Majoritário | 88,98 (0,70) | 87,19 (0,17) | 72,31 (0,69) | 61,51 (0,45) |
| Majoritário ×3 | 88,53 (0,69) | 87,19 (0,30) | 72,05 (0,59) | 61,33 (0,42) |
| Perspectivista | — | 87,41 (0,58) | 73,36 (0,52) | 61,87 (0,49) |
| Soft labels | 89,54 (0,64) | 87,39 (0,51) | 72,97 (0,54) | 61,68 (0,38) |
| Label smoothing | — | 87,45 (0,48) | 72,29 (0,45) | 61,58 (0,28) |
| Minoria embaralhada | — | 87,37 (0,56) | 72,24 (0,38) | 61,37 (0,38) |

**ECE (%)** (o majoritário não tem probabilidades salvas)

<sub>notebook §6: `ece`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 11,28 (0,70) | 12,44 (0,29) | 26,73 (2,16) | 32,86 (2,40) |
| Perspectivista | — | 7,92 (0,49) | 12,71 (0,82) | 21,50 (0,85) |
| Soft labels | 5,73 (0,65) | 8,08 (0,46) | 14,59 (1,17) | 23,67 (1,09) |
| Label smoothing | — | 7,83 (1,04) | 13,52 (2,00) | 23,09 (0,52) |
| Minoria embaralhada | — | 8,21 (0,86) | 11,91 (2,22) | 22,37 (1,24) |

![Macro-F1 × ECE por regime](figuras/rq6_f1_ece.png)

*Figura: macro-F1 (eixo x) e ECE (eixo y) de cada regime, com o IC 95% individual nos dois eixos. A linha tracejada é o macro-F1 do voto majoritário, que não tem ECE. Em macro-F1 os ICs individuais se sobrepõem; as conclusões vêm da comparação pareada por fold (§1 e §2), que remove a variação entre folds. No Movie Review só há três regimes (§0.4).*

Em uma frase: **preservar a divergência nunca piora o macro-F1, melhora pouco (até ~1 pp) e onde melhora depende da classe que a LLM minoritária escolheu; a calibração melhora muito, mas esse ganho vem de qualquer suavização do alvo, não da informação da divergência.**

## 1. Desempenho (macro-F1)

### 1.1 Acurácia

<sub>notebook §6: `acuracia`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário | 88,98 (0,70) | 87,33 (0,18) | 71,12 (0,72) | 63,79 (0,24) |
| Majoritário ×3 | 88,54 (0,69) | 87,31 (0,31) | 70,84 (0,67) | 63,58 (0,36) |
| Perspectivista | — | 87,54 (0,56) | 72,17 (0,49) | 64,15 (0,46) |
| Soft labels | 89,54 (0,64) | 87,51 (0,50) | 71,84 (0,55) | 63,89 (0,37) |
| Label smoothing | — | 87,56 (0,45) | 71,08 (0,47) | 63,83 (0,38) |
| Minoria embaralhada | — | 87,50 (0,52) | 71,13 (0,47) | 63,76 (0,39) |

Em acurácia, os contrastes levam às mesmas conclusões do macro-F1, com exceção de três ganhos pequenos do DBLP, que aparecem só no macro-F1 e são equivalentes em acurácia:
- perspectivista − majoritário: +0,36 em macro-F1 (IC 95% acima de 0) e +0,36 em acurácia (IC 95% inclui o 0);
- soft labels − majoritário ×3: +0,35 em macro-F1 (IC 95% acima de 0) e +0,31 em acurácia;
- soft labels − minoria embaralhada: +0,31 em macro-F1 (com Bonferroni) e +0,13 em acurácia.

As diferenças pareadas de acurácia estão em `paired.csv` (`metric = accuracy`).

### 1.2 Consolidar × preservar, pareado por fold

<sub>notebook §6: `f1_pareado_consolidar`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário | 4 | **+0,56 [+0,25; +0,88] p=0,0119** | +0,20 [−0,23; +0,64] p=1,0000 | +0,65 [+0,04; +1,27] p=0,1582 † | +0,17 [−0,10; +0,44] p=0,7471 |
| Perspectivista − Majoritário | 3 | — | +0,22 [−0,24; +0,68] p=0,7505 | **+1,05 [+0,69; +1,42] p=0,0003** | +0,36 [+0,00; +0,72] p=0,1476 † |
| Majoritário ×3 − Majoritário | 4 | **−0,44 [−0,75; −0,13] p=0,0428** | +0,00 [−0,26; +0,26] p=1,0000 | −0,26 [−0,90; +0,38] p=1,0000 | −0,18 [−0,43; +0,06] p=0,5071 |
| Soft labels − Majoritário ×3 | 4 | **+1,01 [+0,69; +1,33] p=0,0002** | +0,20 [−0,42; +0,83] p=1,0000 | **+0,92 [+0,46; +1,37] p=0,0054** | +0,35 [+0,05; +0,66] p=0,1088 † |
| Perspectivista − Majoritário ×3 | 3 | — | +0,22 [−0,13; +0,57] p=0,4566 | **+1,32 [+0,81; +1,82] p=0,0007** | **+0,54 [+0,19; +0,90] p=0,0220** |
| Soft labels − Perspectivista | 3 | — | −0,02 [−0,76; +0,73] p=1,0000 | −0,40 [−0,92; +0,12] p=0,3512 | −0,19 [−0,46; +0,08] p=0,4235 |

- **Preservar nunca perde para consolidar.** Nenhum regime que preserva a divergência fica abaixo do majoritário em nenhum dataset.
- **Os ganhos são pequenos e dependem do dataset:**
  - **Books (8 classes, 29,5% de 2x1):** o perspectivista ganha **+1,05 pp** (p Bonf. = 0,0003). Os soft labels ganham +0,65 pp, com IC 95% acima de 0, mas sem resistir a Bonferroni (p = 0,158).
  - **Movie Review (2 classes):** os soft labels ganham **+0,56 pp** (p = 0,012).
  - **DBLP (10 classes):** só ganhos marginais contra o majoritário (perspectivista +0,36, IC 95% [+0,00; +0,72]). Contra o ×3, o perspectivista ganha +0,54 (p = 0,022).
  - **AGNews:** tudo equivalente (Δ ≤ 0,22 pp).
- **A repetição não explica o ganho.** O majoritário ×3 nunca supera o majoritário (equivalente em três datasets, −0,44 pp no Movie Review). Logo, a vantagem do perspectivista sobre o ×3 (mesmo número de linhas: +1,32 em Books e +0,54 em DBLP) vem das linhas com o voto minoritário, não das linhas a mais.
- **As duas formas de preservar empatam:** soft labels × perspectivista é equivalente nos três datasets.

### 1.3 Controles: o ganho vem da classe minoritária ou de suavizar o alvo?

<sub>notebook §6: `f1_pareado_controles`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Label smoothing | 3 | — | −0,06 [−0,67; +0,54] p=1,0000 | **+0,68 [+0,29; +1,06] p=0,0102** | +0,10 [−0,14; +0,34] p=1,0000 |
| Soft labels − Minoria embaralhada | 3 | — | +0,02 [−0,38; +0,43] p=1,0000 | **+0,72 [+0,22; +1,23] p=0,0312** | **+0,31 [+0,20; +0,41] p=0,0003** |
| Label smoothing − Majoritário ×3 | 3 | — | +0,27 [−0,04; +0,57] p=0,2111 | +0,24 [−0,16; +0,65] p=0,6292 | +0,25 [−0,12; +0,62] p=0,4699 |
| Minoria embaralhada − Majoritário ×3 | 3 | — | +0,18 [−0,29; +0,66] p=1,0000 | +0,19 [−0,45; +0,83] p=1,0000 | +0,04 [−0,22; +0,31] p=1,0000 |

- **Suavizar o alvo, sozinho, não muda o macro-F1:** os dois controles são equivalentes ao ×3 em todos os datasets (Δ de +0,04 a +0,27 pp), e ficam praticamente no valor do majoritário em Books (72,29 e 72,24 contra 72,31).
- **Books:** os soft labels superam **os dois controles** (+0,68 pp, p = 0,010; +0,72 pp, p = 0,031). Quando os 0,33 vão para todas as classes ou para uma classe sorteada, o ganho dos soft labels desaparece. O ganho depende, portanto, **de qual classe a LLM minoritária escolheu**.
- **DBLP:** os soft labels superam a minoria embaralhada em macro-F1 (+0,31, p = 0,0003), mas não em acurácia (+0,13, equivalente), e empatam com o label smoothing (+0,10). É um efeito mais fraco que o de Books.
- **AGNews:** tudo equivalente; não há ganho a explicar.

### 1.4 Por estrato de concordância

Macro-F1 nos textos de teste 3x0 e 2x1:

<sub>notebook §6: `f1_3x0`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 91,42 (0,72) | 89,43 (0,27) | 77,69 (0,67) | 67,63 (0,56) |
| Perspectivista | — | 89,56 (0,40) | 78,45 (0,70) | 67,99 (0,67) |
| Soft labels | 92,28 (0,54) | 89,58 (0,31) | 78,34 (0,82) | 68,12 (0,63) |
| Label smoothing | — | 89,59 (0,35) | 77,87 (0,77) | 68,02 (0,55) |
| Minoria embaralhada | — | 89,52 (0,36) | 77,89 (0,62) | 67,73 (0,63) |

<sub>notebook §6: `f1_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 65,73 (3,16) | 61,60 (0,99) | 55,81 (1,41) | 43,60 (1,11) |
| Perspectivista | — | 62,55 (1,97) | 58,34 (1,46) | 44,53 (0,77) |
| Soft labels | 67,65 (3,96) | 62,90 (1,94) | 57,04 (1,26) | 43,51 (1,24) |
| Label smoothing | — | 62,73 (1,56) | 55,78 (1,42) | 43,60 (0,96) |
| Minoria embaralhada | — | 62,94 (1,40) | 55,66 (1,77) | 43,40 (1,15) |

Pareado, nos 3x0:

<sub>notebook §6: `f1_3x0_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **+0,86 [+0,40; +1,32] p=0,0087** | +0,15 [−0,14; +0,44] p=0,8917 | **+0,66 [+0,24; +1,07] p=0,0241** | **+0,49 [+0,16; +0,82] p=0,0357** |
| Perspectivista − Majoritário ×3 | 3 | — | +0,13 [−0,05; +0,31] p=0,3395 | **+0,77 [+0,43; +1,10] p=0,0017** | +0,36 [−0,02; +0,73] p=0,1774 |
| Soft labels − Perspectivista | 3 | — | +0,02 [−0,32; +0,37] p=1,0000 | −0,11 [−0,48; +0,26] p=1,0000 | +0,13 [−0,12; +0,39] p=0,8094 |
| Soft labels − Label smoothing | 3 | — | −0,01 [−0,26; +0,24] p=1,0000 | +0,48 [+0,08; +0,87] p=0,0695 † | +0,10 [−0,27; +0,47] p=1,0000 |
| Soft labels − Minoria embaralhada | 3 | — | +0,06 [−0,13; +0,25] p=1,0000 | +0,45 [+0,08; +0,82] p=0,0655 † | **+0,39 [+0,11; +0,68] p=0,0387** |

Pareado, nos 2x1:

<sub>notebook §6: `f1_2x1_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | +1,93 [−1,38; +5,24] p=0,8801 | +1,30 [−1,30; +3,90] p=0,9502 | +1,23 [+0,17; +2,29] p=0,1106 † | −0,09 [−0,89; +0,71] p=1,0000 |
| Perspectivista − Majoritário ×3 | 3 | — | +0,95 [−1,00; +2,91] p=0,7411 | **+2,53 [+1,46; +3,60] p=0,0014** | +0,93 [+0,10; +1,75] p=0,0936 † |
| Soft labels − Perspectivista | 3 | — | +0,35 [−3,19; +3,88] p=1,0000 | −1,30 [−2,32; −0,27] p=0,0572 † | −1,02 [−1,88; −0,15] p=0,0779 † |
| Soft labels − Label smoothing | 3 | — | +0,16 [−2,14; +2,47] p=1,0000 | +1,26 [+0,07; +2,45] p=0,1211 † | −0,09 [−1,24; +1,06] p=1,0000 |
| Soft labels − Minoria embaralhada | 3 | — | −0,04 [−1,85; +1,76] p=1,0000 | +1,38 [+0,25; +2,50] p=0,0652 † | +0,10 [−0,63; +0,83] p=1,0000 |

- **O ganho não fica restrito aos textos ambíguos.** Os soft labels melhoram também os 3x0 (+0,86 no Movie Review, +0,66 em Books e +0,49 no DBLP contra o ×3, todos com Bonferroni). No DBLP, eles superam a minoria embaralhada também nos 3x0 (+0,39, p = 0,039), embora a minoria embaralhada fique no nível do ×3 nesses textos (67,73 contra 67,63).
- **Nos 2x1** o efeito pode ser maior (perspectivista em Books: +2,53 contra +0,77 nos 3x0), mas não em todo caso (soft labels no DBLP: −0,09 contra +0,49 nos 3x0), e a variação entre folds é maior (cerca de 1.000 textos 2x1 por fold em Books e DBLP, 115 no Movie Review). Só o perspectivista em Books resiste a Bonferroni (**+2,53 pp**). Soft labels contra os controles em Books: +1,26 e +1,38 pp, com IC 95% acima de 0, mas não com Bonferroni.
- **Perspectivista × soft labels nos 2x1:** o perspectivista fica à frente em Books (+1,30) e no DBLP (+1,02), com IC 95% fora de 0 mas sem Bonferroni (p = 0,057 e 0,078).

### 1.5 Distância para a anotação humana

<sub>notebook §6: `f1_pareado_benchmark`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Benchmark − Majoritário | 4 | +0,07 [−0,58; +0,71] p=1,0000 | **+7,07 [+6,92; +7,23] p=<10⁻⁴** | **+14,89 [+14,23; +15,56] p=<10⁻⁴** | **+19,93 [+19,45; +20,41] p=<10⁻⁴** |
| Benchmark − Soft labels | 4 | −0,50 [−1,08; +0,08] p=0,3406 | **+6,87 [+6,37; +7,37] p=<10⁻⁴** | **+14,24 [+13,60; +14,89] p=<10⁻⁴** | **+19,76 [+19,31; +20,21] p=<10⁻⁴** |
| Benchmark − Perspectivista | 3 | — | **+6,85 [+6,52; +7,19] p=<10⁻⁴** | **+13,84 [+13,34; +14,35] p=<10⁻⁴** | **+19,57 [+19,13; +20,02] p=<10⁻⁴** |

- Preservar a divergência **não reduz de forma relevante a distância para o benchmark** nos datasets multiclasse: ela passa de 7,07 / 14,89 / 19,93 pp (majoritário) para 6,85 / 13,84 / 19,57 pp (perspectivista). O regime recupera no máximo 1,05 pp de uma distância de 7 a 20 pp.
- **Movie Review:** os soft labels ficam **numericamente acima do benchmark** (89,54 contra 89,04) e são estatisticamente equivalentes a ele (Δ = −0,50, IC [−1,08; +0,08]).

## 2. Calibração (ECE e Brier)

### 2.1 Valores por regime

ECE (%), geral e por estrato:

<sub>notebook §6: `ece_3x0`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 8,45 (0,75) | 9,83 (0,25) | 21,39 (1,64) | 25,25 (1,47) |
| Perspectivista | — | 7,36 (0,52) | 13,30 (0,60) | 19,20 (0,97) |
| Soft labels | 4,51 (0,58) | 7,52 (0,32) | 13,91 (1,09) | 20,35 (1,22) |
| Label smoothing | — | 7,28 (0,77) | 12,62 (1,82) | 20,14 (0,66) |
| Minoria embaralhada | — | 7,61 (0,68) | 11,13 (2,16) | 19,42 (1,08) |

<sub>notebook §6: `ece_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 33,67 (2,96) | 35,93 (1,26) | 37,93 (3,42) | 48,17 (4,65) |
| Perspectivista | — | 13,18 (1,99) | 12,57 (1,57) | 25,78 (1,15) |
| Soft labels | 18,90 (3,78) | 13,28 (2,38) | 16,20 (1,73) | 30,11 (1,20) |
| Label smoothing | — | 13,22 (3,44) | 16,12 (2,32) | 29,03 (1,01) |
| Minoria embaralhada | — | 13,95 (2,88) | 14,62 (2,46) | 28,28 (2,11) |

Brier, geral e nos 2x1:

<sub>notebook §6: `brier`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 0,225 (0,014) | 0,251 (0,007) | 0,553 (0,028) | 0,686 (0,027) |
| Perspectivista | — | 0,210 (0,009) | 0,452 (0,007) | 0,591 (0,013) |
| Soft labels | 0,171 (0,008) | 0,210 (0,008) | 0,451 (0,011) | 0,605 (0,013) |
| Label smoothing | — | 0,214 (0,011) | 0,466 (0,013) | 0,601 (0,008) |
| Minoria embaralhada | — | 0,216 (0,011) | 0,454 (0,015) | 0,594 (0,012) |

<sub>notebook §6: `brier_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 0,670 (0,058) | 0,726 (0,029) | 0,787 (0,042) | 1,017 (0,054) |
| Perspectivista | — | 0,508 (0,030) | 0,591 (0,011) | 0,824 (0,023) |
| Soft labels | 0,490 (0,044) | 0,511 (0,026) | 0,595 (0,023) | 0,853 (0,020) |
| Label smoothing | — | 0,535 (0,048) | 0,629 (0,026) | 0,843 (0,015) |
| Minoria embaralhada | — | 0,540 (0,042) | 0,612 (0,027) | 0,831 (0,029) |

Confiança média (probabilidade máxima, %) nos textos 2x1:

<sub>notebook §6: `confianca_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 99,25 (0,29) | 98,61 (0,61) | 95,46 (3,39) | 93,10 (4,69) |
| Perspectivista | — | 77,11 (3,56) | 71,77 (1,11) | 71,71 (0,65) |
| Soft labels | 81,46 (0,89) | 76,44 (1,81) | 75,38 (1,04) | 74,99 (0,89) |
| Label smoothing | — | 76,47 (2,47) | 72,74 (1,91) | 73,71 (0,83) |
| Minoria embaralhada | — | 77,45 (2,86) | 71,36 (2,20) | 73,27 (1,19) |

- **O alvo duro gera um classificador muito confiante.** Nos 2x1, o ×3 dá em média de 93% a 99% de probabilidade à classe predita, enquanto o macro-F1 nesses textos fica entre 44% e 66%. O resultado é um ECE de 34% a 48% nos 2x1.
- Todos os regimes com alvo em distribuição baixam a confiança nos 2x1 para 71% a 81%.

### 2.2 Pareado por fold

ECE geral:

<sub>notebook §6: `ece_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **−5,56 [−6,32; −4,79] p=<10⁻⁴** | **−4,36 [−4,81; −3,91] p=<10⁻⁴** | **−12,15 [−14,83; −9,47] p=<10⁻⁴** | **−9,18 [−11,52; −6,84] p=<10⁻⁴** |
| Perspectivista − Majoritário ×3 | 3 | — | **−4,52 [−4,98; −4,06] p=<10⁻⁴** | **−14,02 [−15,94; −12,11] p=<10⁻⁴** | **−11,35 [−14,06; −8,65] p=<10⁻⁴** |
| Label smoothing − Majoritário ×3 | 3 | — | **−4,61 [−5,53; −3,68] p=0,0005** | **−13,22 [−16,70; −9,73] p=<10⁻⁴** | **−9,77 [−12,35; −7,18] p=<10⁻⁴** |
| Minoria embaralhada − Majoritário ×3 | 3 | — | **−4,23 [−4,86; −3,60] p=0,0001** | **−14,83 [−17,73; −11,92] p=<10⁻⁴** | **−10,49 [−13,29; −7,69] p=<10⁻⁴** |
| Soft labels − Perspectivista | 3 | — | +0,16 [−0,69; +1,01] p=1,0000 | **+1,88 [+0,71; +3,05] p=0,0166** | **+2,17 [+1,01; +3,33] p=0,0067** |
| Soft labels − Label smoothing | 3 | — | +0,25 [−0,56; +1,06] p=1,0000 | +1,07 [−0,57; +2,71] p=0,5249 | +0,59 [−0,60; +1,77] p=0,8766 |
| Soft labels − Minoria embaralhada | 3 | — | −0,13 [−0,89; +0,62] p=1,0000 | +2,68 [+0,46; +4,90] p=0,0698 † | +1,31 [−0,32; +2,93] p=0,3057 |

ECE nos 2x1:

<sub>notebook §6: `ece_2x1_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **−14,78 [−18,35; −11,20] p=<10⁻⁴** | **−22,65 [−25,14; −20,16] p=<10⁻⁴** | **−21,72 [−26,35; −17,10] p=<10⁻⁴** | **−18,07 [−22,69; −13,44] p=<10⁻⁴** |
| Perspectivista − Majoritário ×3 | 3 | — | **−22,75 [−25,01; −20,49] p=<10⁻⁴** | **−25,36 [−28,92; −21,80] p=<10⁻⁴** | **−22,39 [−27,76; −17,02] p=<10⁻⁴** |
| Label smoothing − Majoritário ×3 | 3 | — | **−22,71 [−25,43; −20,00] p=<10⁻⁴** | **−21,80 [−27,01; −16,60] p=<10⁻⁴** | **−19,14 [−23,95; −14,34] p=<10⁻⁴** |
| Minoria embaralhada − Majoritário ×3 | 3 | — | **−21,98 [−24,07; −19,89] p=<10⁻⁴** | **−23,30 [−27,73; −18,87] p=<10⁻⁴** | **−19,90 [−25,11; −14,68] p=<10⁻⁴** |
| Soft labels − Perspectivista | 3 | — | +0,10 [−3,97; +4,18] p=1,0000 | **+3,63 [+1,92; +5,35] p=0,0029** | **+4,33 [+2,56; +6,09] p=0,0011** |
| Soft labels − Label smoothing | 3 | — | +0,06 [−2,42; +2,55] p=1,0000 | +0,08 [−1,78; +1,94] p=1,0000 | +1,08 [−0,26; +2,41] p=0,3019 |
| Soft labels − Minoria embaralhada | 3 | — | −0,67 [−4,01; +2,67] p=1,0000 | +1,58 [−1,06; +4,21] p=0,6260 | +1,83 [−0,24; +3,90] p=0,2284 |

Brier geral:

<sub>notebook §6: `brier_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **−0,054 [−0,062; −0,046] p=<10⁻⁴** | **−0,041 [−0,051; −0,032] p=0,0010** | **−0,102 [−0,130; −0,074] p=<10⁻⁴** | **−0,081 [−0,107; −0,055] p=0,0002** |
| Perspectivista − Majoritário ×3 | 3 | — | **−0,042 [−0,046; −0,038] p=<10⁻⁴** | **−0,101 [−0,124; −0,079] p=<10⁻⁴** | **−0,095 [−0,123; −0,067] p=<10⁻⁴** |
| Label smoothing − Majoritário ×3 | 3 | — | **−0,037 [−0,044; −0,030] p=0,0004** | **−0,087 [−0,119; −0,055] p=0,0005** | **−0,085 [−0,113; −0,057] p=0,0002** |
| Minoria embaralhada − Majoritário ×3 | 3 | — | **−0,035 [−0,043; −0,026] p=0,0009** | **−0,099 [−0,129; −0,068] p=0,0001** | **−0,092 [−0,121; −0,064] p=0,0001** |
| Soft labels − Perspectivista | 3 | — | +0,000 [−0,008; +0,009] p=1,0000 | −0,001 [−0,011; +0,010] p=1,0000 | +0,014 [+0,001; +0,027] p=0,1021 † |
| Soft labels − Label smoothing | 3 | — | −0,005 [−0,016; +0,007] p=0,9654 | −0,014 [−0,030; +0,001] p=0,1929 | +0,004 [−0,008; +0,015] p=1,0000 |
| Soft labels − Minoria embaralhada | 3 | — | −0,007 [−0,014; +0,001] p=0,1888 | −0,003 [−0,020; +0,014] p=1,0000 | +0,011 [−0,006; +0,028] p=0,4957 |

Brier nos 2x1:

<sub>notebook §6: `brier_2x1_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **−0,180 [−0,232; −0,129] p=<10⁻⁴** | **−0,215 [−0,263; −0,167] p=0,0010** | **−0,193 [−0,246; −0,139] p=<10⁻⁴** | **−0,164 [−0,214; −0,113] p=0,0002** |
| Perspectivista − Majoritário ×3 | 3 | — | **−0,219 [−0,238; −0,200] p=<10⁻⁴** | **−0,196 [−0,239; −0,154] p=<10⁻⁴** | **−0,192 [−0,249; −0,136] p=<10⁻⁴** |
| Label smoothing − Majoritário ×3 | 3 | — | **−0,192 [−0,225; −0,158] p=0,0003** | **−0,158 [−0,222; −0,094] p=0,0010** | **−0,174 [−0,227; −0,120] p=0,0001** |
| Minoria embaralhada − Majoritário ×3 | 3 | — | **−0,186 [−0,231; −0,141] p=0,0010** | **−0,175 [−0,233; −0,117] p=0,0002** | **−0,185 [−0,241; −0,130] p=0,0001** |
| Soft labels − Perspectivista | 3 | — | +0,004 [−0,035; +0,042] p=1,0000 | +0,004 [−0,016; +0,023] p=1,0000 | **+0,029 [+0,009; +0,049] p=0,0303** |
| Soft labels − Label smoothing | 3 | — | −0,023 [−0,075; +0,029] p=0,8431 | −0,034 [−0,063; −0,006] p=0,0687 † | +0,010 [−0,006; +0,026] p=0,6105 |
| Soft labels − Minoria embaralhada | 3 | — | −0,029 [−0,060; +0,002] p=0,1765 | −0,017 [−0,044; +0,010] p=0,5517 | +0,022 [−0,005; +0,049] p=0,3043 |

- **Qualquer alvo em distribuição calibra muito melhor que o alvo duro.** Contra o ×3, os quatro regimes reduzem o ECE geral em 4,2 a 14,8 pp e o ECE nos 2x1 em 14,8 a 25,4 pp, todos com p Bonf. < 0,001. O Brier cai de 0,035 a 0,10 (geral) e de 0,16 a 0,22 (2x1).
- **Os controles calibram tão bem quanto os soft labels.** Entre soft labels e os controles, nenhuma diferença de ECE ou Brier, geral ou nos 2x1, resiste a Bonferroni nos três datasets. Só duas têm IC 95% fora de 0, ambas em Books e em sentidos opostos:
  - a minoria embaralhada tem ECE geral menor que o dos soft labels (11,91 contra 14,59);
  - os soft labels têm Brier nos 2x1 menor que o do label smoothing (−0,034).

  **O ganho de calibração vem de suavizar o alvo dos 2x1, e não da informação contida no voto minoritário.**
- **O perspectivista é mais bem calibrado que os soft labels em Books e DBLP:** ECE 1,88 e 2,17 pp menor (p = 0,017 e 0,007), e 3,63 e 4,33 pp menor nos 2x1. Em Brier a diferença é pequena (só os 2x1 do DBLP resistem a Bonferroni). Em Books, a minoria embaralhada tem ECE geral numericamente menor que o do perspectivista (11,91 contra 12,71); esse par não foi testado.
- **Ressalva:** a referência de alvo duro é o ×3, não o majoritário (§0.4). Os dois têm o mesmo alvo e macro-F1 equivalente, mas o ×3 faz três vezes mais passos por época, o que pode deixá-lo mais confiante que o majoritário simples.

## 3. O classificador aprende a estrutura da divergência?

As métricas desta seção olham só os **textos 2x1 do teste**, que o modelo não viu no treino. Para cada texto, a "classe minoritária" é a escolhida pela LLM que discordou.

### 3.1 O voto minoritário tem informação?

Fração dos textos 2x1 do teste em que **a LLM minoritária acertou** (benchmark = classe minoritária):

<sub>notebook §6: `minoria_certa_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Textos 2x1 do teste | 34,87 (3,02) | 35,98 (0,58) | 31,05 (1,07) | 21,86 (1,21) |

A minoria está certa em 22% (DBLP) a 36% (AGNews) dos textos 2x1. Ou seja, o voto minoritário carrega informação real sobre o rótulo, e não só ruído.

### 3.2 Massa e posto da classe minoritária

Probabilidade média que o classificador dá à classe minoritária (%):

<sub>notebook §6: `massa_minoria_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 36,14 (2,72) | 27,76 (0,59) | 25,13 (0,73) | 24,19 (1,46) |
| Perspectivista | — | 32,04 (1,36) | 29,95 (0,82) | 30,13 (0,48) |
| Soft labels | 37,96 (1,85) | 32,00 (0,50) | 28,83 (0,68) | 29,23 (0,57) |
| Label smoothing | — | 26,40 (2,11) | 21,91 (1,63) | 19,58 (1,00) |
| Minoria embaralhada | — | 26,11 (0,73) | 23,20 (1,32) | 20,69 (0,83) |

Fração dos textos em que a classe minoritária é **a segunda mais provável**, logo depois da majoritária (%):

<sub>notebook §6: `posto_minoria_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 100,00 (0,00) | 67,79 (5,65) | 59,05 (3,40) | 62,22 (3,35) |
| Perspectivista | — | 85,78 (2,10) | 70,87 (0,88) | 74,18 (1,01) |
| Soft labels | 100,00 (0,00) | 87,99 (1,58) | 71,09 (1,14) | 74,45 (1,57) |
| Label smoothing | — | 73,09 (12,99) | 57,41 (6,91) | 50,71 (6,78) |
| Minoria embaralhada | — | 63,88 (11,32) | 61,14 (6,39) | 52,02 (6,42) |

Pareado. No Movie Review, com 2 classes, o posto é trivial e a coluna foi omitida; a massa do Movie Review entra na família de Soft labels − ×3 (m = 4), embora a coluna não apareça:

<sub>notebook §6: `massa_minoria_pareado`</sub>

| Contraste (A − B) | m | AGNews | Books | DBLP |
|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | **+4,24 [+3,44; +5,04] p=0,0005** | **+3,70 [+2,92; +4,48] p=<10⁻⁴** | **+5,04 [+3,78; +6,30] p=<10⁻⁴** |
| Perspectivista − Majoritário ×3 | 3 | **+4,28 [+3,30; +5,26] p=0,0008** | **+4,82 [+4,05; +5,59] p=<10⁻⁴** | **+5,94 [+4,68; +7,20] p=<10⁻⁴** |
| Soft labels − Label smoothing | 3 | **+5,60 [+3,81; +7,39] p=0,0029** | **+6,92 [+5,54; +8,29] p=<10⁻⁴** | **+9,65 [+8,95; +10,36] p=<10⁻⁴** |
| Soft labels − Minoria embaralhada | 3 | **+5,89 [+5,25; +6,54] p=<10⁻⁴** | **+5,63 [+4,60; +6,65] p=<10⁻⁴** | **+8,55 [+7,77; +9,32] p=<10⁻⁴** |
| Soft labels − Perspectivista | 3 | −0,04 [−1,59; +1,51] p=1,0000 | **−1,12 [−1,74; −0,50] p=0,0079** | −0,90 [−1,66; −0,14] p=0,0764 † |

<sub>notebook §6: `posto_minoria_pareado`</sub>

| Contraste (A − B) | m | AGNews | Books | DBLP |
|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 3 | **+20,21 [+14,23; +26,18] p=0,0021** | **+12,05 [+8,14; +15,96] p=0,0002** | **+12,24 [+8,85; +15,62] p=<10⁻⁴** |
| Perspectivista − Majoritário ×3 | 3 | **+17,99 [+12,21; +23,77] p=0,0030** | **+11,82 [+7,90; +15,75] p=0,0002** | **+11,96 [+9,03; +14,90] p=<10⁻⁴** |
| Soft labels − Label smoothing | 3 | +14,90 [+2,64; +27,17] p=0,0839 † | **+13,69 [+6,61; +20,76] p=0,0053** | **+23,75 [+17,38; +30,11] p=<10⁻⁴** |
| Soft labels − Minoria embaralhada | 3 | **+24,11 [+12,57; +35,65] p=0,0132** | **+9,95 [+3,58; +16,32] p=0,0192** | **+22,43 [+15,62; +29,24] p=0,0001** |
| Soft labels − Perspectivista | 3 | +2,22 [+0,50; +3,93] p=0,0688 † | +0,22 [−0,66; +1,11] p=1,0000 | +0,27 [−1,48; +2,02] p=1,0000 |

- **Os regimes que veem o voto minoritário real aprendem para onde a divergência aponta**, e generalizam isso para textos novos:
  - nos três datasets multiclasse, soft labels e perspectivista dão de 29% a 32% de probabilidade à classe minoritária, contra 24% a 28% no ×3 e 20% a 26% nos controles;
  - a classe minoritária é a segunda mais provável em 71% a 88% dos textos, contra 59% a 68% no ×3 e 51% a 73% nos controles.
- **Os controles não aprendem essa estrutura.** O label smoothing espalha a massa e a minoria embaralhada a joga em classes sorteadas. Os dois ficam **abaixo até do ×3** na massa da classe minoritária, nos três datasets; no posto, ficam no nível do ×3 (51% a 73%, contra 59% a 68%). Soft labels contra os controles: +5,6 a +9,7 pp de massa e +10 a +24 pp de posto, quase todos com Bonferroni.
- **Soft labels × perspectivista:** praticamente iguais; o perspectivista põe 1,1 pp a mais de massa na minoria em Books (p = 0,008).

### 3.3 Consequência prática: top-2 e acertos da minoria

Acurácia top-2 nos textos 2x1 (%):

<sub>notebook §6: `top2_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 100,00 (0,00) | 87,08 (1,63) | 80,71 (1,81) | 64,09 (1,55) |
| Perspectivista | — | 93,64 (1,96) | 84,66 (0,77) | 65,27 (1,13) |
| Soft labels | 100,00 (0,00) | 94,23 (0,61) | 85,91 (0,97) | 65,23 (1,19) |
| Label smoothing | — | 91,29 (3,65) | 79,94 (3,82) | 60,84 (2,78) |
| Minoria embaralhada | — | 84,97 (6,33) | 82,44 (2,89) | 61,39 (3,15) |

<sub>notebook §6: `top2_2x1_pareado`</sub>

| Contraste (A − B) | m | AGNews | Books | DBLP |
|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 3 | **+7,15 [+5,20; +9,10] p=0,0016** | **+5,20 [+3,14; +7,26] p=0,0009** | +1,14 [+0,16; +2,12] p=0,0822 † |
| Perspectivista − Majoritário ×3 | 3 | **+6,57 [+3,09; +10,04] p=0,0189** | **+3,95 [+1,99; +5,91] p=0,0041** | +1,18 [+0,12; +2,25] p=0,0983 † |
| Soft labels − Label smoothing | 3 | +2,93 [−0,32; +6,19] p=0,1999 | **+5,97 [+1,72; +10,22] p=0,0335** | **+4,39 [+1,99; +6,79] p=0,0076** |
| Soft labels − Minoria embaralhada | 3 | **+9,25 [+3,07; +15,44] p=0,0426** | +3,47 [+0,38; +6,56] p=0,0949 † | +3,83 [+0,83; +6,84] p=0,0540 † |
| Soft labels − Perspectivista | 3 | +0,58 [−0,99; +2,16] p=1,0000 | **+1,25 [+0,38; +2,13] p=0,0307** | −0,04 [−0,55; +0,47] p=1,0000 |

Acurácia nos textos 2x1 em que **a LLM minoritária acertou** (%):

<sub>notebook §6: `acc_minoria_certa_2x1`</sub>

| Regime | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|
| Majoritário ×3 | 52,99 (6,47) | 44,13 (2,24) | 40,27 (1,95) | 39,21 (3,46) |
| Perspectivista | — | 45,11 (4,97) | 44,71 (1,95) | 40,40 (2,41) |
| Soft labels | 53,63 (8,11) | 43,48 (5,20) | 43,72 (3,54) | 39,69 (2,80) |
| Label smoothing | — | 44,08 (4,33) | 41,27 (3,10) | 37,93 (2,19) |
| Minoria embaralhada | — | 44,27 (3,88) | 41,68 (2,69) | 38,57 (3,33) |

<sub>notebook §6: `acc_minoria_certa_pareado`</sub>

| Contraste (A − B) | m | Movie Review | AGNews | Books | DBLP |
|---|---|---|---|---|---|
| Soft labels − Majoritário ×3 | 4 | +0,64 [−3,05; +4,33] p=1,0000 | −0,64 [−7,69; +6,41] p=1,0000 | +3,45 [+0,23; +6,66] p=0,1526 † | +0,48 [−2,26; +3,22] p=1,0000 |
| Perspectivista − Majoritário ×3 | 3 | — | +0,98 [−3,55; +5,51] p=1,0000 | **+4,44 [+1,90; +6,98] p=0,0099** | +1,19 [−2,25; +4,62] p=1,0000 |
| Soft labels − Label smoothing | 3 | — | −0,59 [−7,64; +6,45] p=1,0000 | +2,45 [−0,03; +4,94] p=0,1579 | +1,76 [+0,05; +3,47] p=0,1341 † |
| Soft labels − Minoria embaralhada | 3 | — | −0,79 [−5,26; +3,69] p=1,0000 | +2,04 [−0,70; +4,78] p=0,3806 | +1,12 [−1,44; +3,68] p=1,0000 |
| Soft labels − Perspectivista | 3 | — | −1,63 [−10,33; +7,08] p=1,0000 | −0,99 [−4,68; +2,69] p=1,0000 | −0,70 [−2,66; +1,25] p=1,0000 |

- **A estrutura aprendida aparece no top-2, não no top-1.** Com soft labels, a classe certa está entre as duas mais prováveis em 94,2% (AGNews), 85,9% (Books) e 65,2% (DBLP) dos textos 2x1, contra 87,1 / 80,7 / 64,1 no ×3 (+7,2 e +5,2 pp com Bonferroni em AGNews e Books). Contra os controles, o ganho chega a +9,3 pp.
- **O top-1 quase não muda.** Quando a minoria está certa, o perspectivista acerta 4,4 pp a mais que o ×3 em Books (p = 0,010). Nenhuma outra diferença resiste a Bonferroni. A maior delas é a dos soft labels contra o ×3 em Books, +3,45 pp, só no IC 95%. Uma explicação provável: com cerca de 30% de massa, a classe minoritária raramente passa à frente da majoritária na predição.

## 4. Leitura para o texto (RQ6)

1. **Resposta à RQ6: preservar.** Preservar a divergência nunca prejudicou o desempenho e trouxe ganhos pequenos de macro-F1 em três dos quatro datasets:
   - Books: +1,05 pp com o perspectivista;
   - Movie Review: +0,56 pp com soft labels;
   - DBLP: ganhos marginais (+0,36 pp contra o majoritário, só no IC 95%);
   - AGNews: equivalente.
   A distância para a anotação humana fica essencialmente igual nos multiclasse (de 7,1–19,9 pp com o majoritário para 6,9–19,8 pp com soft labels ou perspectivista): preservar a divergência não substitui rótulos melhores.
2. **Os controles separam dois efeitos que costumam ser confundidos:**
   - **Calibração = efeito de suavizar o alvo.** Qualquer alvo em distribuição reduz o ECE nos 2x1 em 15 a 25 pp, e os controles calibram tão bem quanto os soft labels. Atribuir a melhora de calibração à "informação da divergência" seria incorreto.
   - **Macro-F1 e estrutura = efeito da classe minoritária real.** Em Books, o ganho de macro-F1 dos soft labels some nos dois controles; no DBLP, some na minoria embaralhada. Só quem vê o voto minoritário real aprende para onde a divergência aponta em textos novos (massa, posto e top-2 da classe minoritária).
3. **O voto minoritário é informativo:** nos 2x1, a LLM minoritária acerta de 22% a 36% das vezes. Consolidar descarta essa informação.
4. **Qual forma de preservar:** soft labels e perspectivista empatam em macro-F1. O perspectivista é um pouco mais bem calibrado em Books e DBLP, mas usa três vezes mais linhas de treino (e, portanto, três vezes mais passos por época). Os soft labels obtêm quase o mesmo com uma linha por texto.

Sugestão de frase: *"Preservar a divergência não prejudicou o classificador em nenhum dataset e melhorou o macro-F1 em até 1,05 pp. Os controles mostram que o ganho dos soft labels depende da classe efetivamente escolhida pelo anotador minoritário, enquanto a melhora de calibração decorre apenas de suavizar o alvo."*

## 5. Ressalvas

- **Majoritário anterior à RQ6 (§0.4):** sem probabilidades salvas e treinado com 0,21% a 0,80% de textos a mais (os que têm uma resposta inválida, mas maioria válida). A calibração do alvo duro foi medida no majoritário ×3.
- **Uma única semente (42):** o pareamento por fold captura a variação entre folds, não entre inicializações.
- **Tamanho das amostras:** o AGNews tem 5 folds (t com 4 graus de liberdade, ICs mais largos). Os estratos 2x1 do Movie Review têm cerca de 115 textos por fold, o que torna as métricas por estrato desse dataset ruidosas.
- **Movie Review:** sem os controles (não se aplicam) e sem o perspectivista (§0.4). As famílias de contraste com o Movie Review têm m = 4; as demais, m = 3.

## Apêndice: artefatos e código

- **Notebook:** [resultados_rq6.ipynb](resultados_rq6.ipynb). Gera todas as tabelas deste relatório a partir das pastas da §0.1. As tabelas Markdown foram montadas a partir dos CSVs em `data/results_new/mq/resultados_rq6/`:
  - `execucoes.csv`, `composicao_treino.csv`;
  - `teste_por_fold.csv`: textos avaliados em cada fold, por regime (o mesmo em todos);
  - `folds.csv`: todas as métricas por fold, em formato longo;
  - `individual.csv`: média e IC 95% de cada regime;
  - `paired.csv`: todos os contrastes, com IC 95%, IC de Bonferroni, p de Bonferroni e de BH;
  - `resultados_rq6.json`: tudo junto.
- **Comparação pareada:** [regime_comparison.py](../../systems/fine_tune_system/evaluation/regime_comparison.py) localiza a última execução de cada regime (inclusive as antigas, sem `config.json`, pelo nome da pasta) e lê as métricas por fold e por estrato. [paired_comparator.py](../../systems/fine_tune_system/evaluation/paired_comparator.py) faz o IC e o t pareado.
- **Estrutura da divergência (§3):** [disagreement_structure.py](../../systems/fine_tune_system/evaluation/disagreement_structure.py). Lê as probabilidades do teste (`predictions.csv` de cada fold) e o consenso, e mede:

  | Métrica no CSV | O que é |
  |---|---|
  | `top2`, `top2_3x0`, `top2_2x1` | acurácia top-2 |
  | `confidence`, `confidence_3x0`, `confidence_2x1` | probabilidade máxima média |
  | `p_majority_2x1`, `p_minority_2x1` | probabilidade média da classe majoritária / minoritária das LLMs |
  | `minority_second_2x1` | fração em que a minoritária é a mais provável depois da majoritária |
  | `share_minority_right_2x1` | fração em que o benchmark label é a classe minoritária |
  | `acc_majority_right_2x1`, `acc_minority_right_2x1` | acurácia quando acertou a maioria / a minoria das LLMs |

- **Alvos de controle:** [control_target_builder.py](../../systems/llm_annotation_system/soft_labels/control_target_builder.py).

[^dblp-repetidos]: O benchmark do DBLP tem textos repetidos entre folds. A checagem de vazamento do pipeline tira do teste de cada fold os textos que também estão no treino desse fold; por isso o teste do DBLP soma um pouco menos que os textos anotados. É uma característica do próprio benchmark, não da anotação.
