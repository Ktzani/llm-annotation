# Relatório de resultados: RQ6 (consolidar ou preservar a divergência?)

> **RQ6.** A divergência entre anotadores deve ser consolidada em um único rótulo ou preservada no treinamento?
>
> **Finalidade:** reunir os números para escrever a seção da RQ6 do artigo (Books e DBLP, quatro regimes).
> **Reprodução:** [resultados_rq6.ipynb](resultados_rq6.ipynb) (executado em 2026-12-13). Saídas em
> `data/results_new/mq/resultados_rq6/` (JSON + um CSV por tabela) e figura em [figuras/rq6/figura12_regimes_f1_ece.png](figuras/rq6/figura12_regimes_f1_ece.png) (também em PDF).
> **De onde vem cada número:** toda tabela abaixo traz, logo acima, o nome da saída que a gera na seção 6 do notebook
> (`notebook §6: <nome>`); as mesmas tabelas ficam em `tabelas_relatorio.json`. Os números citados no texto saem dessas tabelas.

## 0. Fontes e convenções

### 0.1 Regimes comparados

| Regime | `training_mode` | Alvo nos 3x0 | Alvo nos 2x1 |
|---|---|---|---|
| (1) Voto majoritário | `aggregated` | 1,0 na majoritária | 1,0 na majoritária |
| (2) Soft labels (distribuição dos votos) | `soft_labels` | 1,0 na majoritária | 0,67 na majoritária e 0,33 na minoritária |
| (3) Label smoothing (controle) | `label_smoothing` | 1,0 na majoritária | 0,67 na majoritária e 0,33/(K−1) em cada outra classe |
| (4) Minoria embaralhada (controle) | `shuffled_minority` | 1,0 na majoritária | 0,67 na majoritária e 0,33 numa classe sorteada ≠ majoritária |

- Os quatro regimes têm **o mesmo alvo nos 3x0** e uma linha por texto. Nos 2x1, o voto majoritário usa o alvo duro; soft labels e os dois controles diferem **apenas na classe que recebe os 0,33**.
- Hiperparâmetros iguais em todos: RoBERTa-base, lr 5e-5, 20 épocas, batch 64, max_length 256, seed 42, validação cruzada com os 10 folds do benchmark.
- Execuções usadas (a última concluída de cada regime, na pasta da anotação da rodada final):

<sub>notebook §6: `execucoes`</sub>

| Dataset | Anotação | Voto majoritário | Soft labels | Label smoothing | Minoria embaralhada |
|---|---|---|---|---|---|
| Books | `2026-09-13_07-19-54` | `v10_roberta-base_regime-majoritario` | `v6_roberta-base_regime-soft-labels` | `v8_roberta-base_regime-label-smoothing` | `v9_roberta-base_regime-minoria-embaralhada` |
| DBLP | `2026-09-13_18-46-30` | `v9_roberta-base_regime-majoritario` | `v6_roberta-base_regime-soft-labels` | `v7_roberta-base_regime-label-smoothing` | `v8_roberta-base_regime-minoria-embaralhada` |

- O voto majoritário da RQ6 é uma execução própria (`*_regime-majoritario`), que salva as probabilidades do teste. Por isso o macro-F1 dele difere em centésimos do "sem filtro" das RQ1–RQ3 (Books 72,27 contra 72,31; DBLP 61,57 contra 61,51).

### 0.2 Treino e teste

Em cada fold do benchmark, o treino são os outros 9 folds e o teste é o próprio fold.

| | Treino | Teste |
|---|---|---|
| Textos | os do treino do fold, **menos** os 1x1x1 e os textos em que alguma LLM deu resposta inválida | o fold de teste **inteiro**: nenhum texto sai por causa das LLMs |
| Rótulo | o das LLMs, na forma de cada regime (§0.1) | o benchmark label (anotação humana) |
| Igual entre os regimes? | sim (mesmos textos nos quatro) | sim, fold a fold |

- **O treino pode ter menos textos; o teste, não.** Os textos que saem do treino continuam no teste, com o rótulo humano, e entram em todas as métricas.

<sub>notebook §6: `treino_teste`</sub>

| Dataset | Textos anotados | Saem do treino: 1x1x1 | Saem do treino: alguma resposta inválida | Treino | Teste (todos os folds, todos os regimes) |
|---|---|---|---|---|---|
| Books | 33.594 | 766 | 211 | 32.617 (97,1%) | 33.594 |
| DBLP | 38.053 | 1.024 | 161 | 36.868 (96,9%) | 38.010 |

- Contagens somando todos os folds.[^dblp-repetidos] O notebook confere que o treino tem o mesmo número de textos nos quatro regimes e que o teste é o mesmo em todos, fold a fold.

Composição do treino por padrão de concordância e alvos de controle nos 2x1:

<sub>notebook §6: `composicao`</sub>

| Dataset | Classes | Textos no treino | 3x0 | 2x1 | Label smoothing: massa em cada outra classe | Minoria embaralhada: sorteada = minoria real (acaso) |
|---|---|---|---|---|---|---|
| Books | 8 | 32.617 | 23.007 | 9.610 (29,5%) | 0,048 | 14,6% (14,3%) |
| DBLP | 10 | 36.868 | 25.823 | 11.045 (30,0%) | 0,037 | 11,2% (11,1%) |

- **Minoria embaralhada:** a classe sorteada coincidiu com a minoria real numa fração igual à do acaso, como esperado de um sorteio sem tratamento especial. O mapeamento texto → classe sorteada está em `shuffled_minority_mapping.csv` de cada execução.

### 0.3 Métricas e teste estatístico

- **Desempenho:** macro-F1 e acurácia, em pp, contra os benchmark labels do fold de teste.
- **Calibração:** ECE sobre a confiança máxima (15 faixas de mesma largura, em pp) e Brier multiclasse (Σₖ (pₖ − yₖ)², de 0 a 2). Para os dois, menor é melhor.
- **Estratos 3x0 e 2x1:** o padrão de concordância das três LLMs **no próprio texto de teste**. As LLMs anotaram o dataset inteiro, então todo texto de teste tem os três votos. Os textos 1x1x1 e com voto inválido entram nas métricas gerais, mas não são analisados à parte.
- **Comparação pareada por fold**, mesmo método das RQ1–RQ3: dᵢ = Aᵢ − Bᵢ em cada fold, conclusão pelo IC 95% (t de Student) da média de dᵢ, e t pareado com Bonferroni e Benjamini-Hochberg.
  - **Uma família de correção por contraste e métrica, com m = 2** (Books e DBLP).
  - Contrastes: (2) − (1), (2) − (3), (2) − (4), (3) − (1) e (4) − (1); no macro-F1, também benchmark − cada regime (o benchmark só tem macro-F1 por fold).
  - Convenção: Δ = A − B. Em ECE e Brier, Δ negativo ⇒ A melhor.
- **Tabelas de regime:** média entre os folds e, entre parênteses, a meia-largura do IC 95%.
- **Tabelas pareadas:** para cada dataset, Δ (± meia-largura do IC 95%), p de Bonferroni e p de BH. **Negrito** = significativo com Bonferroni (p < 0,05); **†** = o IC 95% exclui o 0, mas o efeito não resiste a Bonferroni. O IC ajustado por Bonferroni de cada linha está em `paired.csv`.

## Resumo geral

**Macro-F1 (%)**

<sub>notebook §6: `f1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Benchmark | 87,21 (0,58) | 81,44 (0,53) |
| Voto majoritário | 72,27 (0,38) | 61,57 (0,36) |
| Soft labels | 72,97 (0,54) | 61,68 (0,38) |
| Label smoothing | 72,29 (0,45) | 61,58 (0,28) |
| Minoria embaralhada | 72,24 (0,38) | 61,37 (0,38) |

**ECE (%)**

<sub>notebook §6: `ece`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 25,09 (2,73) | 33,41 (0,83) |
| Soft labels | 14,59 (1,17) | 23,67 (1,09) |
| Label smoothing | 13,52 (2,00) | 23,09 (0,52) |
| Minoria embaralhada | 11,91 (2,22) | 22,37 (1,24) |

![Macro-F1 × ECE por regime](figuras/rq6/figura12_regimes_f1_ece.png)

*Figura 12: macro-F1 (eixo x) e ECE (eixo y) de cada regime, com o IC 95% individual nos dois eixos. Em macro-F1 os ICs individuais se sobrepõem; as conclusões vêm da comparação pareada por fold (§1 e §2), que remove a variação entre folds.*

Em uma frase: **preservar a divergência com soft labels nunca piora o macro-F1 e melhora 0,69 pp em Books, e esse ganho depende da classe que a LLM minoritária escolheu; a calibração melhora muito, mas esse ganho vem de qualquer suavização do alvo, não da informação da divergência.**

## 1. Desempenho

### 1.1 Acurácia

<sub>notebook §6: `acuracia`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 71,08 (0,45) | 63,78 (0,41) |
| Soft labels | 71,84 (0,55) | 63,89 (0,37) |
| Label smoothing | 71,08 (0,47) | 63,83 (0,38) |
| Minoria embaralhada | 71,13 (0,47) | 63,76 (0,39) |

### 1.2 Pareado por fold

Macro-F1:

<sub>notebook §6: `f1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **+0,69 (± 0,47)** | 0,0178 | 0,0178 | +0,11 (± 0,34) | 0,9915 | 0,4957 |
| Soft labels − Label smoothing | **+0,68 (± 0,39)** | 0,0068 | 0,0068 | +0,10 (± 0,24) | 0,7364 | 0,3682 |
| Soft labels − Minoria embaralhada | **+0,72 (± 0,51)** | 0,0208 | 0,0104 | **+0,31 (± 0,10)** | 0,0002 | 0,0002 |
| Label smoothing − Voto majoritário | +0,02 (± 0,32) | 1,0000 | 0,9584 | +0,01 (± 0,30) | 1,0000 | 0,9584 |
| Minoria embaralhada − Voto majoritário | −0,03 (± 0,49) | 1,0000 | 0,8845 | −0,20 (± 0,37) | 0,5107 | 0,5107 |

Acurácia:

<sub>notebook §6: `acuracia_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **+0,76 (± 0,50)** | 0,0152 | 0,0152 | +0,11 (± 0,44) | 1,0000 | 0,5899 |
| Soft labels − Label smoothing | **+0,76 (± 0,47)** | 0,0111 | 0,0111 | +0,05 (± 0,37) | 1,0000 | 0,7544 |
| Soft labels − Minoria embaralhada | **+0,71 (± 0,47)** | 0,0150 | 0,0150 | +0,13 (± 0,30) | 0,7223 | 0,3611 |
| Label smoothing − Voto majoritário | +0,00 (± 0,37) | 1,0000 | 0,9999 | +0,06 (± 0,36) | 1,0000 | 0,9999 |
| Minoria embaralhada − Voto majoritário | +0,04 (± 0,49) | 1,0000 | 0,8781 | −0,02 (± 0,30) | 1,0000 | 0,8781 |

- **Preservar nunca perde para consolidar.** Os soft labels ficam acima do voto majoritário nos dois datasets.
- **Books:** os soft labels ganham **+0,69 pp** de macro-F1 (p Bonf. = 0,018) e **+0,76 pp** de acurácia (p = 0,015).
- **DBLP:** soft labels e voto majoritário são equivalentes (+0,11 pp em macro-F1 e em acurácia).
- **Os controles mostram de onde vem o ganho:**
  - suavizar o alvo, sozinho, não muda o desempenho: label smoothing e minoria embaralhada ficam no nível do voto majoritário nos dois datasets (Δ de −0,20 a +0,02 pp em macro-F1, nenhum significativo);
  - em **Books**, os soft labels superam **os dois controles** em macro-F1 (+0,68 pp, p = 0,007; +0,72 pp, p = 0,021) e em acurácia (+0,76 e +0,71 pp). Quando os 0,33 vão para todas as classes ou para uma classe sorteada, o ganho some. O ganho depende, portanto, **de qual classe a LLM minoritária escolheu**;
  - no **DBLP**, os soft labels superam a minoria embaralhada em macro-F1 (+0,31 pp, p = 0,0002), mas não em acurácia (+0,13), e empatam com o label smoothing (+0,10). É um efeito mais fraco que o de Books.

### 1.3 Por estrato de concordância

Macro-F1 nos textos de teste 3x0 e 2x1:

<sub>notebook §6: `f1_3x0`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 77,83 (0,74) | 68,02 (0,79) |
| Soft labels | 78,34 (0,82) | 68,12 (0,63) |
| Label smoothing | 77,87 (0,77) | 68,02 (0,55) |
| Minoria embaralhada | 77,89 (0,62) | 67,73 (0,63) |

<sub>notebook §6: `f1_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 56,25 (1,09) | 43,74 (1,22) |
| Soft labels | 57,04 (1,26) | 43,51 (1,24) |
| Label smoothing | 55,78 (1,42) | 43,60 (0,96) |
| Minoria embaralhada | 55,66 (1,77) | 43,40 (1,15) |

Pareado, nos 3x0:

<sub>notebook §6: `f1_3x0_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | +0,51 (± 0,50) † | 0,0895 | 0,0895 | +0,11 (± 0,36) | 1,0000 | 0,5184 |
| Soft labels − Label smoothing | **+0,48 (± 0,39)** | 0,0464 | 0,0464 | +0,10 (± 0,37) | 1,0000 | 0,5538 |
| Soft labels − Minoria embaralhada | **+0,45 (± 0,37)** | 0,0437 | 0,0218 | **+0,39 (± 0,29)** | 0,0258 | 0,0218 |
| Label smoothing − Voto majoritário | +0,04 (± 0,26) | 1,0000 | 0,9800 | +0,01 (± 0,57) | 1,0000 | 0,9800 |
| Minoria embaralhada − Voto majoritário | +0,06 (± 0,47) | 1,0000 | 0,7729 | −0,29 (± 0,59) | 0,6124 | 0,6124 |

Pareado, nos 2x1:

<sub>notebook §6: `f1_2x1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | +0,79 (± 1,06) | 0,2490 | 0,2490 | −0,23 (± 0,84) | 1,0000 | 0,5481 |
| Soft labels − Label smoothing | +1,26 (± 1,19) † | 0,0807 | 0,0807 | −0,09 (± 1,15) | 1,0000 | 0,8594 |
| Soft labels − Minoria embaralhada | **+1,38 (± 1,13)** | 0,0434 | 0,0434 | +0,10 (± 0,73) | 1,0000 | 0,7540 |
| Label smoothing − Voto majoritário | −0,47 (± 1,12) | 0,7389 | 0,7389 | −0,14 (± 1,01) | 1,0000 | 0,7629 |
| Minoria embaralhada − Voto majoritário | −0,59 (± 0,91) | 0,3599 | 0,3599 | −0,34 (± 1,01) | 0,9465 | 0,4732 |

- **O ganho não fica restrito aos textos ambíguos.** Em Books, os soft labels superam os dois controles também nos 3x0 (+0,48 e +0,45 pp, com Bonferroni) e ficam +0,51 pp acima do voto majoritário (IC 95% acima de 0, p Bonf. = 0,090). No DBLP, eles superam a minoria embaralhada nos 3x0 (+0,39 pp, p = 0,026).
- **Nos 2x1** a diferença numérica é maior em Books (+1,38 pp contra a minoria embaralhada, p = 0,043; +1,26 pp contra o label smoothing, só no IC 95%), mas a variação entre folds também é maior (cerca de 1.000 textos 2x1 por fold). Contra o voto majoritário, +0,79 pp, sem significância. No DBLP, tudo equivalente nos 2x1.

### 1.4 Distância para a anotação humana

<sub>notebook §6: `f1_pareado_benchmark`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Benchmark − Voto majoritário | **+14,93 (± 0,58)** | <10⁻⁴ | <10⁻⁴ | **+19,87 (± 0,52)** | <10⁻⁴ | <10⁻⁴ |
| Benchmark − Soft labels | **+14,24 (± 0,65)** | <10⁻⁴ | <10⁻⁴ | **+19,76 (± 0,45)** | <10⁻⁴ | <10⁻⁴ |
| Benchmark − Label smoothing | **+14,92 (± 0,62)** | <10⁻⁴ | <10⁻⁴ | **+19,86 (± 0,53)** | <10⁻⁴ | <10⁻⁴ |
| Benchmark − Minoria embaralhada | **+14,96 (± 0,79)** | <10⁻⁴ | <10⁻⁴ | **+20,07 (± 0,46)** | <10⁻⁴ | <10⁻⁴ |

- Nenhum regime aproxima de forma relevante o classificador do benchmark: a distância vai de 14,93 pp (voto majoritário) para 14,24 pp (soft labels) em Books, e de 19,87 para 19,76 pp no DBLP. Os dois controles ficam na mesma distância do voto majoritário.

## 2. Calibração (ECE, Brier e confiança)

### 2.1 Valores por regime

ECE (%) por estrato:

<sub>notebook §6: `ece_3x0`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 20,26 (1,82) | 25,56 (0,66) |
| Soft labels | 13,91 (1,09) | 20,35 (1,22) |
| Label smoothing | 12,62 (1,82) | 20,14 (0,66) |
| Minoria embaralhada | 11,13 (2,16) | 19,42 (1,08) |

<sub>notebook §6: `ece_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 35,26 (4,73) | 49,37 (2,36) |
| Soft labels | 16,20 (1,73) | 30,11 (1,20) |
| Label smoothing | 16,12 (2,32) | 29,03 (1,01) |
| Minoria embaralhada | 14,62 (2,46) | 28,28 (2,11) |

Brier, geral e por estrato:

<sub>notebook §6: `brier`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 0,534 (0,026) | 0,689 (0,010) |
| Soft labels | 0,451 (0,011) | 0,605 (0,013) |
| Label smoothing | 0,466 (0,013) | 0,601 (0,008) |
| Minoria embaralhada | 0,454 (0,015) | 0,594 (0,012) |

<sub>notebook §6: `brier_3x0`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 0,427 (0,018) | 0,522 (0,013) |
| Soft labels | 0,382 (0,012) | 0,482 (0,014) |
| Label smoothing | 0,388 (0,012) | 0,482 (0,011) |
| Minoria embaralhada | 0,379 (0,015) | 0,476 (0,011) |

<sub>notebook §6: `brier_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 0,757 (0,053) | 1,026 (0,032) |
| Soft labels | 0,595 (0,023) | 0,853 (0,020) |
| Label smoothing | 0,629 (0,026) | 0,843 (0,015) |
| Minoria embaralhada | 0,612 (0,027) | 0,831 (0,029) |

Confiança média (probabilidade máxima, %), por estrato:

<sub>notebook §6: `confianca_3x0`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 97,51 (2,02) | 98,65 (0,45) |
| Soft labels | 91,54 (1,12) | 93,64 (0,90) |
| Label smoothing | 89,32 (2,20) | 93,28 (0,50) |
| Minoria embaralhada | 87,96 (2,17) | 92,39 (0,99) |

<sub>notebook §6: `confianca_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 93,27 (4,30) | 94,32 (1,84) |
| Soft labels | 75,38 (1,04) | 74,99 (0,89) |
| Label smoothing | 72,74 (1,91) | 73,71 (0,83) |
| Minoria embaralhada | 71,36 (2,20) | 73,27 (1,19) |

- **O alvo duro gera um classificador muito confiante.** Nos 2x1, o voto majoritário dá em média 93% a 94% de probabilidade à classe predita, enquanto o macro-F1 nesses textos fica entre 44% e 56%. O resultado é um ECE de 35% a 49% nos 2x1.
- Os três regimes com alvo em distribuição baixam a confiança nos 2x1 para 71% a 75%, e nos 3x0 para 88% a 94%.

### 2.2 Pareado por fold

ECE geral:

<sub>notebook §6: `ece_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−10,50 (± 2,14)** | <10⁻⁴ | <10⁻⁴ | **−9,73 (± 1,61)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | +1,07 (± 1,64) | 0,3499 | 0,2922 | +0,59 (± 1,19) | 0,5844 | 0,2922 |
| Soft labels − Minoria embaralhada | **+2,68 (± 2,22)** | 0,0465 | 0,0465 | +1,31 (± 1,62) | 0,2038 | 0,1019 |
| Label smoothing − Voto majoritário | **−11,57 (± 2,42)** | <10⁻⁴ | <10⁻⁴ | **−10,32 (± 1,16)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−13,18 (± 3,34)** | <10⁻⁴ | <10⁻⁴ | **−11,04 (± 1,51)** | <10⁻⁴ | <10⁻⁴ |

ECE nos 3x0:

<sub>notebook §6: `ece_3x0_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−6,35 (± 1,23)** | <10⁻⁴ | <10⁻⁴ | **−5,20 (± 1,14)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | +1,29 (± 1,57) | 0,1906 | 0,1906 | +0,21 (± 1,20) | 1,0000 | 0,6959 |
| Soft labels − Minoria embaralhada | **+2,78 (± 2,16)** | 0,0344 | 0,0344 | +0,94 (± 1,37) | 0,3140 | 0,1570 |
| Label smoothing − Voto majoritário | **−7,64 (± 1,74)** | <10⁻⁴ | <10⁻⁴ | **−5,42 (± 0,79)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−9,13 (± 2,59)** | <10⁻⁴ | <10⁻⁴ | **−6,14 (± 1,05)** | <10⁻⁴ | <10⁻⁴ |

ECE nos 2x1:

<sub>notebook §6: `ece_2x1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−19,05 (± 4,09)** | <10⁻⁴ | <10⁻⁴ | **−19,26 (± 2,73)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | +0,08 (± 1,86) | 1,0000 | 0,9255 | +1,08 (± 1,33) | 0,2012 | 0,2012 |
| Soft labels − Minoria embaralhada | +1,58 (± 2,63) | 0,4173 | 0,2087 | +1,83 (± 2,07) | 0,1523 | 0,1523 |
| Label smoothing − Voto majoritário | **−19,13 (± 4,06)** | <10⁻⁴ | <10⁻⁴ | **−20,34 (± 2,57)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−20,63 (± 5,16)** | <10⁻⁴ | <10⁻⁴ | **−21,09 (± 2,50)** | <10⁻⁴ | <10⁻⁴ |

Brier geral:

<sub>notebook §6: `brier_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−0,082 (± 0,025)** | <10⁻⁴ | <10⁻⁴ | **−0,084 (± 0,019)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | −0,014 (± 0,016) | 0,1286 | 0,1286 | +0,004 (± 0,012) | 0,9917 | 0,4958 |
| Soft labels − Minoria embaralhada | −0,003 (± 0,017) | 1,0000 | 0,6872 | +0,011 (± 0,017) | 0,3305 | 0,3305 |
| Label smoothing − Voto majoritário | **−0,068 (± 0,025)** | 0,0004 | 0,0002 | **−0,087 (± 0,013)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−0,079 (± 0,028)** | 0,0003 | 0,0001 | **−0,095 (± 0,016)** | <10⁻⁴ | <10⁻⁴ |

Brier nos 3x0:

<sub>notebook §6: `brier_3x0_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−0,045 (± 0,013)** | <10⁻⁴ | <10⁻⁴ | **−0,040 (± 0,012)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | −0,006 (± 0,011) | 0,5722 | 0,5722 | −0,000 (± 0,010) | 1,0000 | 0,9881 |
| Soft labels − Minoria embaralhada | +0,003 (± 0,014) | 1,0000 | 0,6068 | +0,006 (± 0,011) | 0,4858 | 0,4858 |
| Label smoothing − Voto majoritário | **−0,039 (± 0,015)** | 0,0004 | 0,0002 | **−0,040 (± 0,010)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−0,048 (± 0,017)** | 0,0002 | 0,0001 | **−0,046 (± 0,009)** | <10⁻⁴ | <10⁻⁴ |

Brier nos 2x1:

<sub>notebook §6: `brier_2x1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−0,162 (± 0,051)** | 0,0001 | <10⁻⁴ | **−0,173 (± 0,035)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | **−0,034 (± 0,028)** | 0,0458 | 0,0458 | +0,010 (± 0,016) | 0,4070 | 0,2035 |
| Soft labels − Minoria embaralhada | −0,017 (± 0,027) | 0,3678 | 0,1839 | +0,022 (± 0,027) | 0,2028 | 0,1839 |
| Label smoothing − Voto majoritário | **−0,128 (± 0,049)** | 0,0005 | 0,0002 | **−0,183 (± 0,029)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−0,145 (± 0,054)** | 0,0004 | 0,0002 | **−0,195 (± 0,033)** | <10⁻⁴ | <10⁻⁴ |

Confiança nos 3x0:

<sub>notebook §6: `confianca_3x0_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−5,98 (± 1,29)** | <10⁻⁴ | <10⁻⁴ | **−5,01 (± 1,12)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | **+2,22 (± 1,55)** | 0,0206 | 0,0206 | +0,36 (± 1,14) | 0,9982 | 0,4991 |
| Soft labels − Minoria embaralhada | **+3,58 (± 2,07)** | 0,0071 | 0,0071 | +1,25 (± 1,37) | 0,1377 | 0,0688 |
| Label smoothing − Voto majoritário | **−8,20 (± 1,87)** | <10⁻⁴ | <10⁻⁴ | **−5,37 (± 0,70)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−9,56 (± 2,63)** | <10⁻⁴ | <10⁻⁴ | **−6,26 (± 1,12)** | <10⁻⁴ | <10⁻⁴ |

Confiança nos 2x1:

<sub>notebook §6: `confianca_2x1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **−17,89 (± 3,71)** | <10⁻⁴ | <10⁻⁴ | **−19,33 (± 2,32)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | **+2,64 (± 1,44)** | 0,0050 | 0,0050 | +1,28 (± 1,35) | 0,1219 | 0,0609 |
| Soft labels − Minoria embaralhada | **+4,02 (± 1,90)** | 0,0020 | 0,0020 | +1,72 (± 1,64) † | 0,0846 | 0,0423 |
| Label smoothing − Voto majoritário | **−20,53 (± 3,56)** | <10⁻⁴ | <10⁻⁴ | **−20,61 (± 2,28)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−21,92 (± 4,91)** | <10⁻⁴ | <10⁻⁴ | **−21,05 (± 2,10)** | <10⁻⁴ | <10⁻⁴ |

- **Qualquer alvo em distribuição calibra muito melhor que o alvo duro.** Contra o voto majoritário, os três regimes reduzem o ECE geral em 9,7 a 13,2 pp, o ECE nos 3x0 em 5,2 a 9,1 pp e o ECE nos 2x1 em 19 a 21 pp, todos com p Bonf. < 10⁻⁴. O Brier cai de 0,068 a 0,095 (geral) e de 0,128 a 0,195 (2x1), todos com Bonferroni.
- **Os controles calibram tão bem quanto os soft labels, ou melhor.** Em ECE, nenhuma diferença entre soft labels e label smoothing é significativa. A minoria embaralhada tem ECE menor que o dos soft labels em Books (geral: 11,91 contra 14,59, Δ = +2,68, p = 0,047; 3x0: Δ = +2,78, p = 0,034). Em Brier, só uma diferença resiste a Bonferroni: nos 2x1 de Books, os soft labels ficam 0,034 abaixo do label smoothing (p = 0,046).

  **O ganho de calibração vem de suavizar o alvo dos 2x1, e não da informação contida no voto minoritário.**
- **Confiança:** os soft labels ficam um pouco mais confiantes que os controles em Books (+2,2 a +4,0 pp, com Bonferroni nos dois estratos), o que é coerente com o ECE ligeiramente maior que o da minoria embaralhada.

## 3. O classificador aprende a estrutura da divergência?

As métricas desta seção olham só os **textos 2x1 do teste**, que o modelo não viu no treino. Para cada texto, a "classe minoritária" é a escolhida pela LLM que discordou.

### 3.1 O voto minoritário tem informação?

Fração dos textos 2x1 do teste em que **a LLM minoritária acertou** (benchmark = classe minoritária):

<sub>notebook §6: `minoria_certa_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Textos 2x1 do teste | 31,05 (1,07) | 21,86 (1,21) |

A minoria está certa em 31% (Books) e 22% (DBLP) dos textos 2x1. Ou seja, o voto minoritário carrega informação real sobre o rótulo, e não só ruído.

### 3.2 Massa e posto da classe minoritária

Probabilidade média que o classificador dá à classe minoritária (%):

<sub>notebook §6: `massa_minoria_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 25,61 (1,24) | 24,04 (1,18) |
| Soft labels | 28,83 (0,68) | 29,23 (0,57) |
| Label smoothing | 21,91 (1,63) | 19,58 (1,00) |
| Minoria embaralhada | 23,20 (1,32) | 20,69 (0,83) |

Fração dos textos em que a classe minoritária é **a segunda mais provável**, logo depois da majoritária (%):

<sub>notebook §6: `posto_minoria_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 63,03 (2,57) | 62,24 (2,72) |
| Soft labels | 71,09 (1,14) | 74,45 (1,57) |
| Label smoothing | 57,41 (6,91) | 50,71 (6,78) |
| Minoria embaralhada | 61,14 (6,39) | 52,02 (6,42) |

Pareado:

<sub>notebook §6: `massa_minoria_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **+3,21 (± 1,01)** | 0,0001 | <10⁻⁴ | **+5,20 (± 0,99)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | **+6,92 (± 1,37)** | <10⁻⁴ | <10⁻⁴ | **+9,65 (± 0,71)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Minoria embaralhada | **+5,63 (± 1,03)** | <10⁻⁴ | <10⁻⁴ | **+8,55 (± 0,77)** | <10⁻⁴ | <10⁻⁴ |
| Label smoothing − Voto majoritário | **−3,70 (± 1,43)** | 0,0005 | 0,0002 | **−4,46 (± 0,94)** | <10⁻⁴ | <10⁻⁴ |
| Minoria embaralhada − Voto majoritário | **−2,41 (± 0,85)** | 0,0002 | 0,0001 | **−3,35 (± 1,11)** | 0,0002 | 0,0001 |

<sub>notebook §6: `posto_minoria_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **+8,06 (± 2,61)** | 0,0001 | <10⁻⁴ | **+12,21 (± 2,57)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Label smoothing | **+13,69 (± 7,07)** | 0,0036 | 0,0018 | **+23,75 (± 6,36)** | <10⁻⁴ | <10⁻⁴ |
| Soft labels − Minoria embaralhada | **+9,95 (± 6,37)** | 0,0128 | 0,0064 | **+22,43 (± 6,81)** | <10⁻⁴ | <10⁻⁴ |
| Label smoothing − Voto majoritário | −5,62 (± 7,06) | 0,2105 | 0,1052 | **−11,53 (± 7,26)** | 0,0116 | 0,0116 |
| Minoria embaralhada − Voto majoritário | −1,89 (± 5,53) | 0,9195 | 0,4598 | **−10,21 (± 7,73)** | 0,0305 | 0,0305 |

- **Só o regime que vê o voto minoritário real aprende para onde a divergência aponta**, e generaliza isso para textos novos:
  - os soft labels dão 29% de probabilidade à classe minoritária, contra 24% a 26% no voto majoritário (+3,2 e +5,2 pp, com Bonferroni) e 20% a 23% nos controles;
  - a classe minoritária é a segunda mais provável em 71% (Books) e 74% (DBLP) dos textos, contra 62% a 63% no voto majoritário (+8,1 e +12,2 pp) e 51% a 61% nos controles.
- **Os controles não aprendem essa estrutura.** O label smoothing espalha a massa e a minoria embaralhada a joga em classes sorteadas. Os dois ficam **abaixo até do voto majoritário** na massa da classe minoritária (−2,4 a −4,5 pp, todos com Bonferroni) e, no DBLP, também no posto (−11,5 e −10,2 pp). Soft labels contra os controles: +5,6 a +9,7 pp de massa e +10 a +24 pp de posto, todos com Bonferroni.

### 3.3 Consequência prática: top-2 e acertos da minoria

Acurácia top-2 nos textos 2x1 (%):

<sub>notebook §6: `top2_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 83,37 (1,68) | 65,08 (0,74) |
| Soft labels | 85,91 (0,97) | 65,23 (1,19) |
| Label smoothing | 79,94 (3,82) | 60,84 (2,78) |
| Minoria embaralhada | 82,44 (2,89) | 61,39 (3,15) |

<sub>notebook §6: `top2_2x1_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | **+2,54 (± 1,70)** | 0,0160 | 0,0160 | +0,15 (± 1,23) | 1,0000 | 0,7895 |
| Soft labels − Label smoothing | **+5,97 (± 4,25)** | 0,0223 | 0,0112 | **+4,39 (± 2,40)** | 0,0051 | 0,0051 |
| Soft labels − Minoria embaralhada | +3,47 (± 3,09) † | 0,0633 | 0,0316 | **+3,83 (± 3,00)** | 0,0360 | 0,0316 |
| Label smoothing − Voto majoritário | −3,43 (± 3,94) | 0,1611 | 0,0806 | **−4,24 (± 2,70)** | 0,0123 | 0,0123 |
| Minoria embaralhada − Voto majoritário | −0,93 (± 2,20) | 0,7257 | 0,3628 | **−3,68 (± 2,90)** | 0,0366 | 0,0366 |

Acurácia nos textos 2x1 em que **a LLM minoritária acertou** (%):

<sub>notebook §6: `acc_minoria_certa_2x1`</sub>

| Regime | Books | DBLP |
|---|---|---|
| Voto majoritário | 41,58 (2,22) | 39,36 (2,53) |
| Soft labels | 43,72 (3,54) | 39,69 (2,80) |
| Label smoothing | 41,27 (3,10) | 37,93 (2,19) |
| Minoria embaralhada | 41,68 (2,69) | 38,57 (3,33) |

<sub>notebook §6: `acc_minoria_certa_pareado`</sub>

| Contraste (A − B) | Books: Δ (± IC 95%) | Books: p Bonf. | Books: p BH | DBLP: Δ (± IC 95%) | DBLP: p Bonf. | DBLP: p BH |
|---|---|---|---|---|---|---|
| Soft labels − Voto majoritário | +2,14 (± 3,55) | 0,4125 | 0,4125 | +0,33 (± 1,95) | 1,0000 | 0,7110 |
| Soft labels − Label smoothing | +2,45 (± 2,49) | 0,1053 | 0,0526 | +1,76 (± 1,71) † | 0,0894 | 0,0526 |
| Soft labels − Minoria embaralhada | +2,04 (± 2,74) | 0,2538 | 0,2538 | +1,12 (± 2,56) | 0,6972 | 0,3486 |
| Label smoothing − Voto majoritário | −0,32 (± 2,41) | 1,0000 | 0,7730 | −1,43 (± 2,23) | 0,3606 | 0,3606 |
| Minoria embaralhada − Voto majoritário | +0,10 (± 1,85) | 1,0000 | 0,9055 | −0,79 (± 3,32) | 1,0000 | 0,9055 |

- **A estrutura aprendida aparece no top-2, não no top-1.** Com soft labels, a classe certa está entre as duas mais prováveis em 85,9% (Books) e 65,2% (DBLP) dos textos 2x1, contra 83,4% e 65,1% no voto majoritário (+2,5 pp com Bonferroni em Books). Contra os controles, o ganho vai de +3,5 a +6,0 pp (com Bonferroni em três dos quatro casos), e os controles ficam abaixo do voto majoritário no DBLP (−4,2 e −3,7 pp).
- **O top-1 quase não muda.** Quando a minoria está certa, os soft labels acertam 2,1 pp (Books) e 0,3 pp (DBLP) a mais que o voto majoritário, sem significância; nenhuma diferença desta tabela resiste a Bonferroni. Uma explicação provável: com cerca de 29% de massa, a classe minoritária raramente passa à frente da majoritária na predição.

## 4. Leitura para o texto (RQ6)

1. **Resposta à RQ6: preservar.** Preservar a divergência com soft labels nunca prejudicou o desempenho:
   - Books: +0,69 pp de macro-F1 e +0,76 pp de acurácia sobre o voto majoritário, com Bonferroni;
   - DBLP: equivalente (+0,11 pp).
   A distância para a anotação humana fica essencialmente igual (de 14,9 para 14,2 pp em Books; de 19,9 para 19,8 pp no DBLP): preservar a divergência não substitui rótulos melhores.
2. **Os controles separam dois efeitos que costumam ser confundidos:**
   - **Calibração = efeito de suavizar o alvo.** Qualquer alvo em distribuição reduz o ECE em 10 a 13 pp (19 a 21 pp nos 2x1), e os controles calibram tão bem quanto os soft labels (a minoria embaralhada, até melhor em Books). Atribuir a melhora de calibração à "informação da divergência" seria incorreto.
   - **Macro-F1 e estrutura = efeito da classe minoritária real.** Em Books, o ganho de macro-F1 dos soft labels some nos dois controles, que ficam no nível do voto majoritário; no DBLP, os soft labels só superam a minoria embaralhada. Só quem vê o voto minoritário real aprende para onde a divergência aponta em textos novos (massa, posto e top-2 da classe minoritária); os controles ficam abaixo até do voto majoritário.
3. **O voto minoritário é informativo:** nos 2x1, a LLM minoritária acerta 31% (Books) e 22% (DBLP) das vezes. Consolidar descarta essa informação.

Sugestão de frase: *"Preservar a divergência como soft labels não prejudicou o classificador e melhorou o macro-F1 em 0,69 pp no Books. Os controles mostram que esse ganho depende da classe efetivamente escolhida pelo anotador minoritário, enquanto a melhora de calibração decorre apenas de suavizar o alvo."*

## 5. Ressalvas

- **Uma única semente (42):** o pareamento por fold captura a variação entre folds, não entre inicializações.
- **Dois datasets:** as famílias de correção têm m = 2, e o efeito no macro-F1 aparece com clareza só em Books.
- **Estratos 2x1:** cerca de 1.000 textos por fold, o que deixa as métricas por estrato mais ruidosas que as gerais.

## Apêndice: artefatos e código

- **Notebook:** [resultados_rq6.ipynb](resultados_rq6.ipynb). Gera todas as tabelas deste relatório a partir das pastas da §0.1. As tabelas Markdown foram montadas a partir dos CSVs em `data/results_new/mq/resultados_rq6/`:
  - `execucoes.csv`, `composicao_treino.csv`;
  - `teste_por_fold.csv`: textos avaliados em cada fold, por regime (o mesmo em todos);
  - `folds.csv`: todas as métricas por fold, em formato longo;
  - `individual.csv`: média e IC 95% de cada regime;
  - `paired.csv`: todos os contrastes, com IC 95%, IC de Bonferroni, p de Bonferroni e de BH;
  - `resultados_rq6.json`: tudo junto.
- **Figura 12:** [figuras/rq6/figura12_regimes_f1_ece.png](figuras/rq6/figura12_regimes_f1_ece.png) (400 dpi) e `.pdf`, gerada na §4 do notebook.
- **Comparação pareada:** [regime_comparison.py](../../systems/fine_tune_system/evaluation/regime_comparison.py) localiza a última execução de cada regime e lê as métricas por fold e por estrato. [paired_comparator.py](../../systems/fine_tune_system/evaluation/paired_comparator.py) faz o IC e o t pareado.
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
