# Relatório de resultados: RQ5 (consenso, domínio e tamanho do texto)

> **RQ5** *(redação a confirmar com o artigo)*. O grau de consenso entre as LLMs, o domínio e o tamanho do texto afetam a qualidade da anotação?
>
> **Finalidade:** reunir os números para escrever a seção da RQ5 do artigo.
> **Reprodução:** dois notebooks, executados em 2026-12-10:
> - [analise_projeto_fatorial_2x2x2.ipynb](analise_projeto_fatorial_2x2x2.ipynb), com saídas em `data/results_new/mq/fatorial_2x2x2/`;
> - [analise_projeto_um_fator_dominio.ipynb](analise_projeto_um_fator_dominio.ipynb), com saídas em `data/results_new/mq/um_fator_dominio/`.
>
> Figuras em [figuras/rq5/](figuras/rq5/).
> **De onde vem cada número:** toda tabela abaixo traz, logo acima, o nome da saída que a gera: `fatorial §13: <nome>` ou `1 fator §12: <nome>` (a seção "Tabelas do relatório" de cada notebook). As mesmas tabelas ficam em `tabelas_relatorio.json` de cada pasta de saída. Os números citados no texto saem dessas tabelas.

## 0. Fontes e convenções

### 0.1 Réplicas

- **Réplica = uma execução completa da anotação do dataset** pelas três LLMs (DeepSeek-R1-8B, Qwen3-8B e Llama3.1-8B), com o consenso por voto majoritário. São as 5 pastas de cada dataset em `data/results_new`.
- A réplica 1 é a anotação da rodada final, a mesma das RQ1–RQ3 e da RQ6. As réplicas 2 a 5 são as execuções repetidas (ambiente de execução: §4).
- O fatorial usa Movie Review e Books. O projeto de 1 fator usa também as 5 pastas de AGNews e DBLP (§2 do notebook de 1 fator).

<sub>fatorial §13: `replicas`</sub>

| Dataset | Mediana do tamanho (caracteres) | Réplica 1 | Réplica 2 | Réplica 3 | Réplica 4 | Réplica 5 |
|---|---|---|---|---|---|---|
| Movie Review | 112 | `2026-09-24_12-48-42` | `2026-11-12_19-27-08` | `2026-11-13_01-45-28` | `2026-11-13_09-42-17` | `2026-11-13_20-03-02` |
| Books | 1.458 | `2026-09-13_07-19-54` | `2026-11-15_05-59-26` | `2026-11-16_22-50-01` | `2026-11-18_16-33-44` | `2026-11-20_01-50-09` |

### 0.2 Resposta

- **Qualidade da anotação = macro-F1** (resposta principal) **e acurácia do rótulo de consenso** contra o benchmark label, em pp.
- **Universo:** textos com benchmark label válido e com maioria entre as LLMs (3x0 ou 2x1) cujo rótulo majoritário é válido. Ficam fora os 1x1x1 e os textos cuja maioria é a resposta inválida.
- **Fatorial:** uma resposta por célula (dataset × consenso × tamanho) e por réplica. **1 fator:** uma resposta por réplica, sobre o universo inteiro (2x1 e 3x0 juntos).

### 0.3 Projeto fatorial 2³ com 5 réplicas

| Fator | −1 | +1 |
|---|---|---|
| B: domínio | Movie Review (geral, 2 classes) | Books (técnico, 8 classes) |
| C: consenso | maioria simples (2x1) | unanimidade (3x0) |
| D: tamanho do texto | curto (≤ mediana) | longo (> mediana) |

- 2³ × 5 = 40 observações. A mediana do tamanho (em caracteres) é calculada por dataset: 112 no Movie Review e 1.458 no Books (tabela da §0.1).
- **Efeitos pela convenção de Jain:**
  - q = Σ(sinal · y)/N, e o "efeito 2q" é a diferença média entre o nível +1 e o −1;
  - % da variação = SSᵢ/SST, com SSᵢ = N·qᵢ²;
  - IC 95% de q com t de 32 g.l. (2³ · (5 − 1)).
- **Duas escalas:** original e logit (log(p/(1 − p))). A inferência reportada é a do logit, que corrige a normalidade dos resíduos (§1.2).
- **Contrastes entre efeitos:** u = Σhᵢqᵢ, com s²ᵤ = s²ₑ·Σhᵢ²/(2³·5) (§1.5).

### 0.4 Projeto de 1 fator (domínio, 4 níveis)

- Fator: dataset, com 4 níveis (AGNews e Movie Review = geral; Books e DBLP = técnico). rⱼ = 5 em todos (N = 20, desenho balanceado).
- ANOVA de 1 fator (Jain): SSA = Σrⱼαⱼ², F = MSA/MSE contra o F tabelado (5%; 3, 16). ICs dos efeitos αⱼ e das diferenças entre pares com t de 16 g.l.

## Resumo geral

![% da variação por efeito, macro-F1 em logit](figuras/rq5/variacao_f1logit.png)

*Figura: % da variação do macro-F1 (logit) explicada por cada efeito do fatorial 2³. Em vermelho, os efeitos principais.*

Em uma frase: **o grau de consenso é o fator que mais pesa na qualidade da anotação (68% da variação; +27,46 pp de macro-F1 de 2x1 para 3x0), seguido do domínio (25%; −14,21 pp do Movie Review para o Books). O tamanho do texto não tem efeito prático (≤ 0,2%).** O projeto de 1 fator ordena os quatro datasets: Movie Review (91,44) > AGNews (86,54) > Books (72,93) > DBLP (62,01), todos diferentes entre si.

## 1. Projeto fatorial 2³ (Movie Review × Books)

### 1.1 Médias por célula

Média (desvio-padrão) das 5 réplicas, em pp. "% do universo" é a fração do universo (§0.2) que cai na célula.

<sub>fatorial §13: `celulas`</sub>

| Dataset | Consenso | Tamanho | Tratamento | Macro-F1 (dp) | Acurácia (dp) | Textos por réplica | % do universo |
|---|---|---|---|---|---|---|---|
| Movie Review | 2x1 | curto | (1) | 67,70 (1,49) | 67,72 (1,49) | 590 | 5,5 |
| Movie Review | 2x1 | longo | d | 63,15 (0,91) | 63,36 (1,03) | 567 | 5,3 |
| Movie Review | 3x0 | curto | c | 94,91 (0,12) | 94,92 (0,12) | 4.759 | 44,7 |
| Movie Review | 3x0 | longo | cd | 94,26 (0,11) | 94,26 (0,11) | 4.724 | 44,4 |
| Books | 2x1 | curto | b | 49,97 (1,29) | 53,59 (1,71) | 4.858 | 14,8 |
| Books | 2x1 | longo | bd | 55,86 (1,14) | 53,59 (1,12) | 4.382 | 13,3 |
| Books | 3x0 | curto | bc | 76,19 (0,14) | 78,05 (0,17) | 11.502 | 35,0 |
| Books | 3x0 | longo | bcd | 81,15 (0,16) | 78,79 (0,09) | 12.142 | 36,9 |

Médias marginais por dataset (média das células), em pp:

<sub>fatorial §13: `consenso_por_dominio`</sub>

| Dataset | F1 2x1 | F1 3x0 | Δ F1 (3x0 − 2x1) | Acurácia 2x1 | Acurácia 3x0 | Δ acurácia (3x0 − 2x1) |
|---|---|---|---|---|---|---|
| Movie Review | 65,42 | 94,59 | +29,16 | 65,54 | 94,59 | +29,05 |
| Books | 52,92 | 78,67 | +25,75 | 53,59 | 78,42 | +24,83 |

<sub>fatorial §13: `tamanho_por_dominio`</sub>

| Dataset | F1 curto | F1 longo | Δ F1 (longo − curto) | Acurácia curto | Acurácia longo | Δ acurácia (longo − curto) |
|---|---|---|---|---|---|---|
| Movie Review | 81,30 | 78,70 | −2,60 | 81,32 | 78,81 | −2,51 |
| Books | 63,08 | 68,50 | +5,42 | 65,82 | 66,19 | +0,37 |

- **O consenso separa a qualidade em dois patamares.** De 2x1 para 3x0, o macro-F1 sobe +29,16 pp no Movie Review e +25,75 pp no Books.
  - Os 3x0 são a maior parte do universo: 89% no Movie Review e 72% no Books.
  - O relatório das RQ1–RQ3 mostra a mesma queda nos 2x1 (24 a 29 pp) nos quatro datasets, com a réplica 1.
- **O domínio desloca os dois patamares:** o Books fica abaixo do Movie Review tanto nos 2x1 (52,92 contra 65,42) quanto nos 3x0 (78,67 contra 94,59).
- **O tamanho do texto age em sentidos opostos nos dois domínios:**
  - no Movie Review, os textos longos perdem 2,60 pp de macro-F1;
  - no Books, ganham 5,42 pp. Esse ganho, porém, é só de macro-F1: a acurácia quase não muda (+0,37 pp, e 53,59 nos dois tamanhos nos 2x1). Isso sugere que curtos e longos têm composições de classes diferentes no Books, e não que as LLMs acertem mais os textos longos.
- **As réplicas variam pouco:** desvio-padrão ≤ 0,16 pp no macro-F1 das células 3x0. Nas 2x1, que têm menos textos (cerca de 570 a 590 por réplica no Movie Review), fica entre 0,91 e 1,49 pp.

### 1.2 Premissas (verificadas antes da análise)

<sub>fatorial §13: `premissas`</sub>

| Resposta | Escala | Shapiro p | Levene p | Bartlett p | Razão das variâncias (máx/mín) | Durbin-Watson |
|---|---|---|---|---|---|---|
| Macro-F1 | original | 0,0022 | 0,2392 | <10⁻⁴ | 195 | 1,43 |
| Macro-F1 | logit | 0,1406 | 0,4931 | 0,0022 | 80 | 1,50 |
| Acurácia | original | 0,0011 | 0,1777 | <10⁻⁴ | 346 | 1,39 |
| Acurácia | logit | 0,0640 | 0,3960 | 0,0003 | 157 | 1,44 |

- **Normalidade:** na escala original, os resíduos não são normais (Shapiro p = 0,0022 no macro-F1 e 0,0011 na acurácia). Em logit, passam (p = 0,14 e 0,064).
- **Homoscedasticidade:**
  - o teste de Levene não rejeita em nenhuma escala (p ≥ 0,18);
  - o de Bartlett rejeita nas duas (em logit, p = 0,0022 no macro-F1 e 0,0003 na acurácia);
  - a razão entre a maior e a menor variância dos 8 tratamentos cai de 195 para 80 no macro-F1 (346 para 157 na acurácia). O logit reduz a heterogeneidade, mas não a elimina. Ela vem do teto: as células 3x0 variam bem menos que as 2x1.
- **No artigo** só entra a escala logit (Figura 6 com um painel; Tabela 15 sem as colunas da escala original).

  A inferência em logit é a mais adequada, mas deve vir com essa ressalva.
- **Durbin-Watson** entre 1,39 e 1,50. A ordem das linhas (dataset, réplica, consenso, tamanho) não é temporal, então o teste serve só como checagem grosseira.

### 1.3 Efeitos no macro-F1

<sub>fatorial §13: `efeitos_f1`</sub>

| Efeito | q (logit) | IC 95% de q | Significativo | % da variação (logit) | Efeito 2q na escala original (pp) | % da variação (original) |
|---|---|---|---|---|---|---|
| B (domínio) | −0,518 | [−0,531; −0,506] | sim | 24,92 | −14,21 | 20,58 |
| C (consenso) | +0,854 | [+0,842; +0,867] | sim | 67,67 | +27,46 | 76,82 |
| D (tamanho) | +0,026 | [+0,013; +0,038] | sim | 0,06 | +1,41 | 0,20 |
| BC | −0,257 | [−0,270; −0,245] | sim | 6,14 | −1,71 | 0,30 |
| BD | +0,108 | [+0,095; +0,120] | sim | 1,08 | +4,01 | 1,64 |
| CD | +0,017 | [+0,004; +0,029] | sim | 0,03 | +0,74 | 0,06 |
| BCD | −0,002 | [−0,014; +0,011] | **não** | 0,00 | −1,21 | 0,15 |
| Erro |  |  |  | 0,11 |  | 0,25 |

![% da variação por efeito, macro-F1 na escala original](figuras/rq5/P2_variacao_fatorial.png)

- **C (consenso):** 67,67% da variação em logit (76,82% na escala original). Passar de 2x1 para 3x0 vale **+27,46 pp** em média.
- **B (domínio):** 24,92% (20,58%). O Books fica **14,21 pp** abaixo do Movie Review.
- **BC:** 6,14% em logit, mas só 0,30% na escala original.
  - O sinal é o mesmo nas duas escalas: o ganho do consenso é maior no Movie Review.
  - O tamanho, porém, depende da escala. Na escala original, o ganho difere 3,4 pp entre os domínios (+29,16 contra +25,75). Em logit, a diferença cresce porque o Movie Review 3x0 (94,59) está perto do teto, onde o logit estica as distâncias.
- **D, BD, CD e BCD:** somados, cerca de 1,2% em logit.
  - D vale +1,41 pp no macro-F1, mas −1,07 pp na acurácia (§1.4): nem o sinal se mantém.
  - BD (+4,01 pp, 1,08% em logit) é o efeito de sentido oposto do tamanho nos dois domínios (§1.1).
- **Significância:** todos os efeitos, menos o BCD, têm IC 95% fora de 0. Com o erro em 0,11% da variação, até um efeito de 0,03% (CD) sai significativo. A leitura deve ser pela % da variação e pelo tamanho do efeito.

### 1.4 Efeitos na acurácia

<sub>fatorial §13: `efeitos_acc`</sub>

| Efeito | q (logit) | IC 95% de q | Significativo | % da variação (logit) | Efeito 2q na escala original (pp) | % da variação (original) |
|---|---|---|---|---|---|---|
| B (domínio) | −0,518 | [−0,532; −0,505] | sim | 25,52 | −14,06 | 21,13 |
| C (consenso) | +0,841 | [+0,827; +0,855] | sim | 67,19 | +26,94 | 77,54 |
| D (tamanho) | −0,035 | [−0,048; −0,021] | sim | 0,11 | −1,07 | 0,12 |
| BC | −0,268 | [−0,282; −0,254] | sim | 6,82 | −2,11 | 0,48 |
| BD | +0,046 | [+0,032; +0,059] | sim | 0,20 | +1,44 | 0,22 |
| CD | +0,014 | [+0,000; +0,027] | sim | 0,02 | +1,11 | 0,13 |
| BCD | −0,003 | [−0,016; +0,011] | **não** | 0,00 | −0,74 | 0,06 |
| Erro |  |  |  | 0,14 |  | 0,32 |

- Mesmo quadro do macro-F1: C 67,19%, B 25,52% e BC 6,82% em logit. O BCD é não significativo, e o CD fica no limite (IC [+0,000; +0,027]).
- D é negativo na acurácia (−1,07 pp) e positivo no macro-F1 (+1,41 pp).

### 1.5 Contrastes entre efeitos (logit)

<sub>fatorial §13: `contrastes`</sub>

| Contraste | Macro-F1 (logit): u [IC 95%] | Acurácia (logit): u [IC 95%] |
|---|---|---|
| C − B (consenso vs domínio) | +1,373 [+1,355; +1,390] | +1,360 [+1,340; +1,379] |
| BC − BD (maiores interações) | −0,365 [−0,383; −0,347] | −0,314 [−0,333; −0,294] |
| principais − interações (médias) | +0,154 [+0,145; +0,164] | +0,149 [+0,138; +0,159] |
| \|C\| − \|B\| | +0,336 [+0,318; +0,354] | +0,323 [+0,303; +0,342] |
| \|BC\| − \|BD\| | +0,150 [+0,132; +0,167] | +0,222 [+0,203; +0,242] |

- **Atenção ao sinal nas três primeiras linhas.** B e C têm sinais opostos, assim como BC e BD.
  - Por isso C − B = |C| + |B| e BC − BD = −(|BC| + |BD|): os dois saem significativos por construção e não dizem qual efeito é maior.
  - "Principais − interações" mistura efeitos de sinais diferentes e também não mede magnitude.
- **As duas últimas linhas comparam magnitudes.** Recodifica-se um fator (o sinal de um fator de 2 níveis é arbitrário) até os dois efeitos ficarem positivos; a variância é a mesma.
  - **|C| − |B| = +0,336 [+0,318; +0,354]:** o consenso pesa mais que o domínio, com 95% de confiança.
  - **|BC| − |BD| = +0,150 [+0,132; +0,167]:** entre as interações, BC é a maior.

### 1.6 Modelo ajustado (logit)

<sub>fatorial §13: `modelo`</sub>

| Resposta | Modelo (x = −1/+1) | s²ₑ (g.l. 32) |
|---|---|---|
| logit(Macro-F1) | ŷ = 1,233 − 0,518·xB + 0,854·xC + 0,026·xD − 0,257·xBC + 0,108·xBD + 0,017·xCD − 0,002·xBCD | 1,509·10⁻³ |
| logit(Acurácia) | ŷ = 1,235 − 0,518·xB + 0,841·xC − 0,035·xD − 0,268·xBC + 0,046·xBD + 0,014·xCD − 0,003·xBCD | 1,810·10⁻³ |

O valor previsto de um tratamento sai trocando cada x pelo sinal do nível (−1/+1). Por exemplo, 3x0 no Movie Review com texto curto: xB = −1, xC = +1, xD = −1.

## 2. Projeto de 1 fator (domínio, 4 datasets)

### 2.1 Réplicas, médias e efeitos

Macro-F1 (pp):

<sub>1 fator §12: `um_fator_f1`</sub>

| Dataset | Domínio | Classes | rⱼ | Réplicas | Média ȳ.ⱼ | Efeito αⱼ [IC 95%] |
|---|---|---|---|---|---|---|
| Movie Review | geral | 2 | 5 | (91,32; 91,39; 91,39; 91,54; 91,54) | 91,44 | +13,21 [+13,10; +13,32] |
| AGNews | geral | 4 | 5 | (86,73; 86,50; 86,49; 86,51; 86,50) | 86,54 | +8,31 [+8,20; +8,42] |
| Books | técnico | 8 | 5 | (73,27; 72,82; 72,86; 72,77; 72,95) | 72,93 | −5,30 [−5,41; −5,19] |
| DBLP | técnico | 10 | 5 | (62,03; 61,94; 62,14; 61,87; 62,07) | 62,01 | −16,22 [−16,33; −16,11] |
| Média geral μ |  |  | 20 |  | 78,23 | IC 95% de μ: [78,17; 78,30] |

Acurácia (pp):

<sub>1 fator §12: `um_fator_acc`</sub>

| Dataset | Domínio | Classes | rⱼ | Réplicas | Média ȳ.ⱼ | Efeito αⱼ [IC 95%] |
|---|---|---|---|---|---|---|
| Movie Review | geral | 2 | 5 | (91,32; 91,40; 91,39; 91,54; 91,54) | 91,44 | +12,86 [+12,74; +12,98] |
| AGNews | geral | 4 | 5 | (86,95; 86,73; 86,73; 86,75; 86,74) | 86,78 | +8,20 [+8,08; +8,32] |
| Books | técnico | 8 | 5 | (71,84; 71,38; 71,34; 71,27; 71,45) | 71,46 | −7,12 [−7,24; −7,00] |
| DBLP | técnico | 10 | 5 | (64,78; 64,65; 64,66; 64,46; 64,65) | 64,64 | −13,94 [−14,06; −13,82] |
| Média geral μ |  |  | 20 |  | 78,58 | IC 95% de μ: [78,51; 78,65] |

- **Ordem dos datasets:** Movie Review (91,44) > AGNews (86,54) > Books (72,93) > DBLP (62,01), a mesma em macro-F1 e acurácia.
  - Os dois domínios gerais ficam acima da média geral (+13,21 e +8,31 pp).
  - Os dois técnicos ficam abaixo (−5,30 e −16,22 pp).
- **No macro-F1, as réplicas de cada dataset diferem no máximo 0,50 pp** (Books: de 72,77 a 73,27).

### 2.2 Tabela ANOVA

<sub>1 fator §12: `um_fator_anova`</sub>

| Resposta | SST (g.l. 19) | SSA (g.l. 3) | SSE (g.l. 16) | % domínio | F | F tabela (5%; 3, 16) | p |
|---|---|---|---|---|---|---|---|
| Macro-F1 | 0,2674 | 0,2673 | 2,8·10⁻⁵ | 99,989 | 50.112 | 3,24 | 5,5·10⁻³² |
| Acurácia | 0,2389 | 0,2388 | 3,3·10⁻⁵ | 99,986 | 38.415 | 3,24 | 4,6·10⁻³¹ |

- **O domínio é significativo:** F = 50.112 contra 3,24 no F tabelado (p = 5,5·10⁻³²).
- O domínio explica 99,989% da variação. O número é quase 100% porque o erro entre réplicas é ínfimo (SSE = 2,8·10⁻⁵). A leitura relevante é a ordem e o tamanho das diferenças, não a magnitude do F.

### 2.3 Comparações entre pares

<sub>1 fator §12: `um_fator_pares`</sub>

| Par (A − B) | Δ macro-F1 [IC 95%] | Δ acurácia [IC 95%] |
|---|---|---|
| AGNews − Movie Review | −4,89 [−5,07; −4,71] | −4,66 [−4,86; −4,47] |
| AGNews − DBLP | +24,53 [+24,35; +24,71] | +22,14 [+21,95; +22,33] |
| AGNews − Books | +13,61 [+13,43; +13,79] | +15,32 [+15,13; +15,51] |
| Movie Review − DBLP | +29,43 [+29,25; +29,60] | +26,80 [+26,61; +26,99] |
| Movie Review − Books | +18,50 [+18,33; +18,68] | +19,98 [+19,79; +20,18] |
| DBLP − Books | −10,92 [−11,10; −10,74] | −6,82 [−7,01; −6,62] |

- **Os 6 pares diferem** em macro-F1 e acurácia (nenhum IC contém 0).
- As diferenças vão de 4,89 pp (AGNews − Movie Review) a 29,43 pp (Movie Review − DBLP).
- Books − DBLP: +10,92 pp em macro-F1, mas só +6,82 pp em acurácia.

### 2.4 Premissas

<sub>1 fator §12: `um_fator_premissas`</sub>

| Resposta | Escala | Shapiro p | Levene p | Bartlett p | Durbin-Watson |
|---|---|---|---|---|---|
| Macro-F1 | original | 0,0451 | 0,7478 | 0,4167 | 2,31 |
| Macro-F1 | logit | 0,0181 | 0,6408 | 0,3351 | 1,73 |
| Acurácia | original | 0,0443 | 0,6645 | 0,2375 | 1,94 |
| Acurácia | logit | 0,0578 | 0,5917 | 0,3885 | 1,58 |

- Levene e Bartlett não rejeitam a homoscedasticidade (p ≥ 0,24).
- A normalidade fica no limite: Shapiro p = 0,045 no macro-F1 e 0,044 na acurácia. O logit não ajuda no macro-F1 (p = 0,018). Com F na casa de 50 mil, a conclusão não depende disso.

## 3. Leitura para o texto (RQ5)

1. **O consenso é o principal determinante da qualidade da anotação.**
   - Textos com unanimidade (3x0) têm, em média, 27,46 pp a mais de macro-F1 que os de maioria simples (2x1). Isso responde por 68% da variação em logit (77% na escala original).
   - O consenso pesa significativamente mais que o domínio (|C| − |B| > 0, §1.5).
   - É um sinal de qualidade disponível sem nenhum rótulo humano.
2. **O domínio vem em segundo.**
   - No fatorial, ele vale 25% da variação: o Books fica 14,21 pp abaixo do Movie Review.
   - No projeto de 1 fator, os quatro datasets diferem entre si, e os gerais superam os técnicos. A distância entre o melhor e o pior chega a 29,43 pp (Movie Review − DBLP).
   - Parte da diferença do 1 fator vem da composição: o Books tem 28% de textos 2x1 no universo, contra 11% no Movie Review (§1.1).
3. **O consenso e o domínio interagem pouco.** O ganho da unanimidade é um pouco maior no Movie Review (+29,16 contra +25,75 pp). A interação vale 6% da variação em logit, mas só 0,3% na escala original (§1.3).
4. **O tamanho do texto não importa** (≤ 0,2% da variação, com sinais opostos em macro-F1 e acurácia). O único efeito visível, o ganho dos textos longos no Books, aparece só no macro-F1.
5. **As réplicas são quase determinísticas.** O erro experimental é de 0,11% a 0,32% da variação no fatorial e de 0,01% no 1 fator. Por isso a leitura é pelo tamanho dos efeitos, não pela significância.

Sugestão de frase: *"O grau de consenso entre as LLMs é o principal determinante da qualidade da anotação: textos com unanimidade têm, em média, 27,5 pp a mais de macro-F1 que os de maioria simples, o que responde por 68% da variação. O domínio vem em segundo (25%), e o tamanho do texto não tem efeito prático."*

## 4. Ressalvas

- **Domínio e número de classes estão confundidos.**
  - No fatorial, B compara 2 classes (Movie Review) com 8 (Books).
  - No 1 fator, a ordem dos quatro datasets coincide com o número de classes (2 < 4 < 8 < 10). Os dados não separam "domínio técnico" de "mais classes".
- **Escolha dos níveis de B:** o fatorial usa Movie Review e Books desde quando só eles tinham 5 réplicas. Agora AGNews e DBLP também têm 5; se o artigo definir B de outra forma, basta trocar `DATASETS` no notebook e reexecutar.
- **Erro experimental ínfimo:** quase todo efeito sai significativo. Interpretar pela % da variação, pelo tamanho do efeito e pelos contrastes de magnitude.
- **Premissas do fatorial:** o logit corrige a normalidade, mas o teste de Bartlett rejeita a homoscedasticidade nas duas escalas (§1.2).
- **Contrastes com sinal (§1.5):** os contrastes C − B e BC − BD comparam efeitos de sinais opostos. Para dizer que um efeito é maior que outro, use os contrastes de magnitude.
- **Ambiente da réplica 1** (coluna `run_env` de cada `annotations.csv`):
  - as réplicas 2 a 5 rodaram todas no RunPod;
  - a réplica 1 do Movie Review, do Books e do DBLP não tem a coluna `run_env`;
  - a do AGNews mistura VM (103.500 textos) e RunPod (24.100).

  A réplica 1 fica acima das demais no macro-F1 do consenso: +0,32 a +0,50 pp no Books e +0,22 a +0,24 pp no AGNews (§2.1). A variação entre réplicas inclui, portanto, a troca de ambiente; ainda assim, é pequena diante dos efeitos.
- **Tamanho relativo:** o corte é na mediana de cada dataset. "Longo" no Movie Review é > 112 caracteres; no Books, > 1.458. O fator D não mede o mesmo tamanho nos dois domínios.

## Apêndice: artefatos

- **Fatorial:** [analise_projeto_fatorial_2x2x2.ipynb](analise_projeto_fatorial_2x2x2.ipynb). Saídas em `data/results_new/mq/fatorial_2x2x2/`:
  - `analise_fatorial_2x2x2.json`: premissas, resultados por célula, análises (original e logit) e contrastes;
  - `resultados_por_celula.json`: as 40 observações;
  - `tabelas_relatorio.json`: as tabelas `fatorial §13`.
- **1 fator:** [analise_projeto_um_fator_dominio.ipynb](analise_projeto_um_fator_dominio.ipynb). Saídas em `data/results_new/mq/um_fator_dominio/`:
  - `analise_um_fator_dominio.json`: observações, premissas e ANOVA (macro-F1 e acurácia);
  - `tabelas_relatorio.json`: as tabelas `1 fator §12`.
- **Figuras** em [figuras/rq5/](figuras/rq5/):
  - `variacao_f1logit.png` e `P2_variacao_fatorial.png`: % da variação do macro-F1 (logit e original);
  - `variacao_acclogit.png` e `variacao_acc.png`: o mesmo para a acurácia;
  - `_prem_um_fator.png`: premissas do 1 fator.
- **Consenso:** `ConsensusCalculator` (voto majoritário), chamado diretamente nos dois notebooks.
