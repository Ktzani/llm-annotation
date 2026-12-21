# Resultados dos experimentos

Este relatório junta os resultados dos experimentos em andamento e é atualizado a cada item concluído. A anotação é a rodada final sem restrição de rótulos: `books/2026-09-13_07-19-54`, `dblp/2026-09-13_18-46-30` e `agnews/2026-10-08_02-20-35`. Nos 2x1 válidos, M é a classe da maioria, m a da minoria, d o modelo dissidente e y a referência (benchmark).

## Andamento

| Tarefa | Concluído | Falta |
|---|---|---|
| Permutação condicional preservando o dissidente | Implementada e testada (Tabela 5). Concluída nas duas bases: Seção 3, Tabelas 11 e 12 e colunas do Permuted nas Tabelas 6, 8, 9 e 10 | — |
| Sementes adicionais (Majority, Votes e Permuted) | Sementes 43 e 44 do Majority e de Votes e semente 43 do Permuted, nas duas bases (Seção 7, Tabelas 13 e 19) | Permuted da semente 44 nas duas bases; depois, os seis testes com Holm sobre as sementes consolidadas e as Tabelas 6 a 12 refeitas |
| Minoria × maioria por dissidente, nas três bases | Tabela 1 | — |
| Precisão das predições salvas | Seção 4: probabilidades completas, sem necessidade de exportar logits | — |
| Cobertura dos blocos para a AUROC intrabloco | Tabelas 3 e 4 | — |
| 2x1 por referência = maioria / minoria / nenhuma | Os cinco regimes nas duas bases (Tabelas 2, 6, 7 e 8) | Sementes adicionais |
| AUROC intrabloco e A_R | Os cinco regimes nas duas bases, incluindo Votes × Permuted (Tabelas 9 e 10) | Sementes adicionais |
| Nadeau–Bengio e os seis testes planejados | Correção usada nas Tabelas 6 e 8 a 12; os seis testes planejados com Holm (Tabela 12) | Figura 2 refeita com Nadeau–Bengio |
| Interação top-2 (exploratória, fora dos seis testes) | Script de reprodução executado e conferido de forma independente a partir das predições; semente 42 nas duas bases, Votes − Majority nas sementes 43 e 44 e os contrastes com o Permuted na semente 43, por semente e consolidados (Seção 8, Tabela 14) | Permuted da semente 44 e, com ela, o consolidado das três sementes nos contrastes com o Permuted |
| Validação humana: ICs pareados do apoio humano, κ e rodadas iniciais × finais | DBLP fechada na 10ª rodada (Seção 9, Tabelas 15 a 18) | Books, quando a coleta fechar (20/12 ou 10ª rodada) |
## Tabelas para enviar

| Tabela | Seção | Tema | Resultado principal | Uso no draft | Arquivo com os dados |
|---|---|---|---|---|---|
| 1 | §1 | Minoria × maioria por dissidente | A minoria supera a maioria só em Books, quando o Qwen3 (+15,6 pp) ou o Llama (+5,3 pp) divergem. Em DBLP e AGNews a maioria vence com todos os dissidentes. | Substitui a coluna M=y da Tabela 3 | `data/results/mq/voto_minoritario/acerto_minoria_maioria_por_dissidente.csv` |
| 2 | §2 | 2x1 por posição da referência | Os dois votos cobrem a referência em 86,6% dos 2x1 em Books e 65,7% em DBLP. A referência fica fora dos dois votos em 13,4% e 34,3%. | §6.1 | (contada de predictions.csv + consenso) |
| 3 | §5 | Cobertura dos blocos (y = M) | Em y = M, todos os folds têm pelo menos 19 blocos elegíveis e mais de 95% dos documentos. Os seis testes planejados podem usar os 10 folds. | Apêndice C | `data/results_new/mq/resultados_rq6/cobertura_blocos.csv` |
| 4 | §5 | Cobertura dos blocos (y ∉ {M, m}) | Com y fora dos dois votos, Books tem cobertura baixa (55–72% dos documentos, 67–216 pares por fold), então fica só como diagnóstico. DBLP cobre 78–87%. | Apêndice C | `data/results_new/mq/resultados_rq6/cobertura_blocos.csv` |
| 5 | §3 | Permutação condicional | A permutação troca 68–70% dos alvos da minoria. Cerca de 30% ficam no lugar porque muitos blocos (M, d) são dominados por uma alternativa. | Apêndice D | `data/results_new/mq/resultados_rq6/permutacao_alvos_trocados.csv` |
| 6 | §2 | Top-2 nos 2x1 | Votes ganha top-2 quando um dos votos é a referência (y = M: +2,0 Books, +1,5 DBLP; y = m: +5,7 e +4,1) e perde quando ela está fora (−2,4 e −4,2). Votes supera o Permuted em +3,5 no total nas duas bases. | §6.1 e Tabela 6 | `data/results_new/mq/resultados_rq6/estratos_2x1_medias.csv`, `estratos_2x1_pareado.csv` e, por fold, `estratos_2x1_folds.csv` |
| 7 | §2 | Entradas e saídas do top-2 | O grupo com a referência fora dos dois votos tira 0,3 ponto do top-2 em Books e 1,5 em DBLP, o que anula os ganhos dos outros grupos em DBLP. Cerca de metade da diferença entre as bases vem da composição. | §6.1 | `data/results_new/mq/resultados_rq6/estratos_2x1_medias.csv` |
| 8 | §2 | Probabilidade da minoria e da referência | Em DBLP, Votes põe a massa extra em m onde m está errada (+7,6 em y = M, +5,3 com y fora, +0,1 em y = m). O Permuted não aumenta p(m) do próprio documento; Votes − Permuted no total = +3,8 (Books) e +5,4 (DBLP). | §6.1 | `data/results_new/mq/resultados_rq6/estratos_2x1_pareado.csv` |
| 9 | §6 | AUROC intrabloco | Em y = M, Votes supera o Majority (+0,042 Books, +0,046 DBLP), o que resiste a Holm. Contra o Permuted, a diferença também é positiva (+0,056 e +0,089, p = 0,014 e 0,029), mas não resiste a Holm. O efeito persiste quando o dissidente erra a referência. Smooth, Random e Permuted não melhoram sobre o Majority. | §5.2 e §5.3 | `data/results_new/mq/resultados_rq6/auroc_intrabloco_individual.csv`, `auroc_intrabloco_pareado.csv` e, por fold, `auroc_intrabloco_folds.csv` |
| 10 | §6 | Excesso de escolha A_R | Em y = M, o excesso de escolha da alternativa do documento sobe +8,9 pp (Books) e +12,7 pp (DBLP) com Votes sobre o Majority, e +9,1 pp (Books) e +23,0 pp (DBLP) sobre o Permuted. | §5.2 e §5.3 | `data/results_new/mq/resultados_rq6/auroc_intrabloco_individual.csv`, `auroc_intrabloco_pareado.csv` e, por fold, `auroc_intrabloco_folds.csv` |
| 11 | §3 | Macro-F1, Brier e ECE com o Permuted | Nas duas bases, o Permuted obtém sobre o Majority um ganho de calibração comparável ao de Votes. Votes − Permuted tem IC contendo zero, o que não demonstra equivalência. Nenhum regime se separa em macro-F1. | Tabela 5 e Figura 2 | `data/results_new/mq/resultados_rq6/permuted_principal_pareado.csv` e, por fold, `permuted_principal_folds.csv` |
| 12 | §3 | Testes planejados | Com Holm sobre os seis testes, a AUROC Votes − Majority resiste nas duas bases (p = 0,009 em Books e 0,005 em DBLP). A AUROC Votes − Permuted não resiste (0,054 e 0,088), e o Brier nos 2x1 Votes − Permuted também não (0,64 nas duas). | §5.3 | `data/results_new/mq/resultados_rq6/testes_planejados.csv` |
| 13 | §7 | Sementes adicionais: cada regime contra a semente 42 | O Majority e Votes (três sementes cada) e o Permuted (semente 43) ficam próximos da semente 42 nas duas bases; só duas das 80 diferenças têm IC fora de zero, ambas pequenas e no Majority. A AUROC do Permuted varia menos entre folds na semente 43 que na 42, mas ainda cerca do dobro de Votes. Votes varia ainda menos que o Majority entre sementes (AUROC intrabloco ±0,002). | Apêndice D (Replication) | `data/results_new/mq/resultados_rq6/sementes_diferenca_vs_42.csv`, `sementes_medias.csv` e, por fold e semente, `sementes_folds.csv` |
| 14 | §8 | Interação top-2 (exploratória) | Votes − Permuted ganha top-2 onde algum voto acerta a referência (+4,1 Books, +5,5 DBLP, 10/10 folds) e fica perto de zero onde nenhum acerta; a interação é +5,9 [3,2; 8,5] em DBLP e tem IC contendo zero em Books. Em Votes − Majority, as sementes 43 e 44 mantêm a direção da 42; consolidada nas três, a interação é +5,9 [3,6; 8,2] em DBLP e +5,2 [0,9; 9,5] em Books. Na semente 43, Votes − Permuted repete o ganho onde algum voto acerta (+2,6 Books, +4,6 DBLP, 10/10); consolidada nas sementes 42 e 43, a interação é +5,1 [2,1; 8,2] em DBLP e tem IC contendo zero em Books. | §6.1, como análise exploratória | `data/results_new/mq/resultados_rq6/top2_interacao_resumo.csv` e, por fold e semente, `top2_interacao_folds.csv` |
| 15 | §9 | Validação humana DBLP: coleta e concordância | O grupo A parou na rodada 7 pelo critério (margem de 4,9%); B e C foram até a 10ª rodada (margens de 7,3% e 5,6%). κ de Fleiss: 0,445 (A), 0,278 (B) e 0,626 (C). | §4.4 e Apêndice B | `data/results_new/mq/validacao_humana/concordancia_por_grupo.csv` |
| 16 | §9 | Validação humana DBLP: desfechos por grupo | Quando as três LLMs divergem da referência (A), os avaliadores apontam erro de rótulo na referência em 66,8% [57,5; 76,0]. Quando concordam com ela (C), a referência está correta em 85,1%. Em B, os desfechos se dividem. | §4.4 | `data/results_new/mq/validacao_humana/desfechos_por_grupo.csv` |
| 17 | §9 | Validação humana DBLP: apoio à minoria e à maioria (grupo B) | Apoio à minoria (= referência) de 38,8% e à maioria de 33,2%. A diferença pareada é +5,7 [−6,0; 17,4]: não se detecta diferença, o que não demonstra equivalência. | Tabela 4 e §4.4 | `data/results_new/mq/validacao_humana/apoio_grupo_b_fechadas.csv` |
| 18 | §9 | Validação humana DBLP: rodadas 1–4 × finais | O κ fica estável em A e C e cai em B (0,374 → 0,185). A diferença pareada do apoio em B tem IC contendo zero nos dois períodos (+8,6 e +4,1). | Apêndice B | `data/results_new/mq/validacao_humana/periodos_rodadas_fechadas.csv` |
| 19 | §7 | Contrastes entre regimes por semente e consolidados | Votes − Majority se repete nas sementes 43 e 44: AUROC intrabloco +0,044 e +0,033 (Books), +0,045 e +0,035 (DBLP). Consolidado nas três sementes: +0,040 e +0,042, ambos com p < 0,001; em Books, macro-F1 (+0,72 [0,27; 1,16]) e top-2 nos 2x1 (+2,2) ficam com IC acima de zero; em DBLP, o top-2 nos 2x1 fica em +1,0 com IC contendo zero. Votes − Permuted na semente 43: AUROC +0,038 (Books) e +0,059 (DBLP), p = 0,005 e 0,004; consolidado nas sementes 42 e 43, +0,047 e +0,074 (p = 0,001 e < 0,001). O Brier nos 2x1 Votes − Permuted continua com IC contendo zero. | §5.3, Tabela 5 e Apêndice D | `data/results_new/mq/resultados_rq6/sementes_contrastes_resumo.csv` e, por fold e semente, `sementes_contrastes_folds.csv` |

## 1. Acerto da minoria × maioria por dissidente

Taxas exatas, calculadas direto dos votos. Elas substituem a coluna M=y da Tabela 3 do draft, que estava reconstruída a partir de valores arredondados; a diferença é de no máximo 0,1 ponto.

**Tabela 1.** Acerto da referência (%) nos 2x1 válidos.

| Base | Dissidente | 2x1 | Minoria acerta (m = y) | Maioria acerta (M = y) | Minoria − maioria (pp) | Nenhum acerta |
|---|---|---|---|---|---|---|
| Books | Qwen3 | 2.064 | **51,84** | 36,29 | **+15,55** | 11,87 |
| Books | Llama 3.1 | 2.646 | **45,65** | 40,40 | **+5,25** | 13,95 |
| Books | DeepSeek-R1 | 4.900 | 14,37 | 71,94 | −57,57 | 13,69 |
| Books | todos | 9.610 | 31,03 | 55,60 | −24,57 | 13,37 |
| DBLP | Qwen3 | 1.785 | 30,31 | 37,37 | −7,06 | 32,32 |
| DBLP | Llama 3.1 | 5.656 | 20,16 | 46,18 | −26,03 | 33,66 |
| DBLP | DeepSeek-R1 | 3.604 | 20,39 | 43,40 | −23,00 | 36,21 |
| DBLP | todos | 11.045 | 21,87 | 43,85 | −21,97 | 34,28 |
| AGNews | Qwen3 | 2.471 | 41,24 | 53,62 | −12,38 | 5,14 |
| AGNews | Llama 3.1 | 5.320 | 42,67 | 49,87 | −7,20 | 7,46 |
| AGNews | DeepSeek-R1 | 4.612 | 25,50 | 68,91 | −43,41 | 5,59 |
| AGNews | todos | 12.403 | 36,00 | 57,70 | −21,70 | 6,30 |

- A minoria supera a maioria em só dois dos nove grupos, ambos em Books: quando o Qwen3 diverge (+15,6 pp) e quando o Llama diverge (+5,3 pp). Nos dois casos o DeepSeek está na maioria.
- Em DBLP e AGNews a maioria vence em todos os dissidentes.
- Em DBLP, a referência fica fora dos dois votos em cerca de um terço dos 2x1 (34,3%), contra 13,4% em Books e 6,3% em AGNews.

## 2. 2x1 do teste por posição da referência

São as ocorrências 2x1 nos folds de teste usados pelos regimes. Em DBLP há 17 ocorrências a menos que na Tabela 1. O dado original tem 75 cópias repetidas de textos; 58 desses textos ficam no treino em todos os folds, e suas cópias nos folds de teste foram retiradas para não haver vazamento. Dessas ocorrências retiradas, 17 são 2x1.

**Tabela 2.** 2x1 do teste por posição da referência.

| Base | 2x1 no teste | y = M | y = m | y fora dos dois votos | Dois votos cobrem y |
|---|---|---|---|---|---|
| Books | 9.610 | 5.343 (55,6%) | 2.982 (31,0%) | 1.285 (13,4%) | 86,6% |
| DBLP | 11.028 | 4.835 (43,8%) | 2.412 (21,9%) | 3.781 (34,3%) | 65,7% |

Os dois votos cobrem a referência em 86,6% dos 2x1 em Books e em 65,7% em DBLP.

**Método.** Para cada regime, fold e grupo: top-1, top-2, p(y) e p(m), com as predições salvas na semente 42. As diferenças Votes − Majority são pareadas por fold, com erro-padrão de Nadeau–Bengio (razão teste/treino 1/9) e IC de 95% com Bonferroni sobre as duas bases, como na Figura 2 do draft. Os ICs da linha "todos" reproduzem os da Figura 2. Não há ajuste entre grupos e métricas: a análise é exploratória.

**Tabela 6.** Top-2 (%) nos 2x1 do teste, por grupo da referência. As duas últimas colunas são diferenças em pontos, com o IC.

| Base | Grupo | Peso no 2x1 | Majority | Votes | Smooth | Random | Permuted | Votes − Majority | Votes − Permuted |
|---|---|---|---|---|---|---|---|---|---|
| Books | y = M | 55,6% | 94,16 | 96,15 | 92,96 | 93,76 | 93,78 | **+2,00** [0,57; 3,42] | **+2,38** [0,40; 4,35] |
| Books | y = m | 31,0% | 83,45 | 89,15 | 76,31 | 80,88 | 82,10 | **+5,70** [0,23; 11,18] | **+7,06** [2,37; 11,74] |
| Books | nenhum | 13,4% | 38,17 | 35,79 | 34,39 | 38,96 | 35,79 | −2,39 [−10,44; 5,67] | 0,00 [−4,69; 4,69] |
| Books | todos | 100% | 83,37 | 85,91 | 79,94 | 82,44 | 82,38 | +2,54 [−0,38; 5,46] | **+3,53** [1,17; 5,89] |
| DBLP | y = M | 43,8% | 95,19 | 96,73 | 92,48 | 93,00 | 93,27 | **+1,54** [0,29; 2,79] | **+3,46** [1,43; 5,50] |
| DBLP | y = m | 21,9% | 79,69 | 83,78 | 67,66 | 69,46 | 74,52 | **+4,09** [0,06; 8,13] | **+9,26** [1,31; 17,22] |
| DBLP | nenhum | 34,3% | 17,26 | 13,03 | 15,81 | 15,79 | 13,42 | **−4,22** [−7,51; −0,94] | −0,39 [−3,11; 2,33] |
| DBLP | todos | 100% | 65,08 | 65,23 | 60,84 | 61,39 | 61,76 | +0,15 [−1,97; 2,27] | **+3,47** [0,25; 6,69] |

**Tabela 7.** Votes em relação a Majority: documentos em que a referência entra no top-2 e em que sai (% do grupo), saldo e contribuição do grupo para o saldo total (peso × saldo, em pontos).

| Base | Grupo | Entra | Sai | Saldo | Contribuição |
|---|---|---|---|---|---|
| Books | y = M | 3,92 | 1,92 | +2,00 | +1,11 |
| Books | y = m | 10,03 | 4,33 | +5,70 | +1,73 |
| Books | nenhum | 10,21 | 12,60 | −2,39 | −0,30 |
| Books | **total** | 6,64 | 4,10 | +2,54 | **+2,54** |
| DBLP | y = M | 3,18 | 1,63 | +1,54 | +0,68 |
| DBLP | y = m | 9,91 | 5,82 | +4,09 | +0,93 |
| DBLP | nenhum | 4,54 | 8,77 | −4,22 | −1,46 |
| DBLP | **total** | 5,13 | 4,98 | +0,15 | **+0,15** |

**Tabela 8.** Probabilidade da minoria, p(m), e da referência, p(y): médias por regime e diferenças em pontos, com o IC.

| Base | Grupo | p(m): Majority / Permuted / Votes | Votes − Majority em p(m) | Votes − Majority em p(y) | Votes − Permuted em p(m) |
|---|---|---|---|---|---|
| Books | y = M | 17,98 / 18,48 / 22,20 | **+4,22** [2,24; 6,19] | **−6,63** [−9,35; −3,91] | **+3,72** [2,23; 5,20] |
| Books | y = m | 41,21 / 38,19 / 42,93 | +1,72 [−2,19; 5,64] | +1,72 [−2,19; 5,64] | **+4,75** [1,03; 8,46] |
| Books | nenhum | 21,15 / 21,69 / 23,73 | +2,58 [−1,05; 6,21] | −1,12 [−6,28; 4,04] | +2,04 [−0,13; 4,21] |
| Books | todos | 25,61 / 25,00 / 28,83 | **+3,21** [1,48; 4,95] | **−3,31** [−5,46; −1,15] | **+3,83** [2,15; 5,50] |
| DBLP | y = M | 16,85 / 17,89 / 24,43 | **+7,58** [5,13; 10,03] | **−8,33** [−10,46; −6,20] | **+6,54** [5,29; 7,80] |
| DBLP | y = m | 38,71 / 34,60 / 38,79 | +0,08 [−2,09; 2,24] | +0,08 [−2,09; 2,24] | **+4,19** [1,68; 6,69] |
| DBLP | nenhum | 23,86 / 24,73 / 29,20 | **+5,34** [2,77; 7,91] | −0,53 [−2,02; 0,97] | **+4,47** [3,36; 5,58] |
| DBLP | todos | 24,04 / 23,88 / 29,23 | **+5,20** [3,49; 6,91] | **−3,80** [−4,93; −2,68] | **+5,35** [4,46; 6,23] |

**Leitura.**

1. **Nos grupos em que um dos votos é a referência, Votes ganha top-2 nas duas bases.** O ganho é de cerca de 2 pontos em y = M e de 4 a 6 pontos em y = m, com todos os ICs acima de zero. Smooth e Random perdem top-2 em y = m (de −2,6 a −12,0 pontos), então o ganho vem da alternativa real, não só de espalhar probabilidade.
2. **Quando a referência está fora dos dois votos, Votes perde top-2**: −2,4 pontos em Books (IC contém zero) e −4,2 em DBLP (IC abaixo de zero). Votes também traz a referência para o top-2 em parte desses documentos (10,2% em Books e 4,5% em DBLP), mas a tira em mais (12,6% e 8,8%, Tabela 7): as perdas superam os ganhos.
3. **A diferença entre as bases vem desse terceiro grupo e da composição.** Em Books ele pesa 13% e tira 0,3 ponto do total; em DBLP pesa 34% e tira 1,5 ponto, o que anula os ganhos dos outros dois grupos (+1,6). Uma comparação com pesos trocados dá cerca de metade da diferença para a composição: os efeitos de DBLP com os pesos de Books dariam +1,6 ponto, e os de Books com os pesos de DBLP dariam +1,3 ponto. A outra metade vem de efeitos menores dentro dos grupos em DBLP, sobretudo a perda maior no grupo "nenhum".
4. **Em DBLP, a probabilidade extra na minoria vai quase toda para onde ela está errada.** Votes aumenta p(m) em 7,6 pontos quando y = M e em 5,3 quando y está fora dos dois votos, mas praticamente não muda p(m) quando m é a referência (+0,1). Em Books o aumento também é maior quando y = M (+4,2), mas a estimativa é positiva nos três grupos, inclusive quando m é a referência (+1,7, IC contém zero). Por isso o estudante de DBLP reproduz mais a divergência (+5,2 pontos em p(m) no total, contra +3,2 em Books) sem ganhar classificação.

5. **O Permuted não reproduz esses ganhos.** Em Books, seu top-2 fica próximo do Majority (82,4 contra 83,4 no total, IC da diferença contendo zero); em DBLP fica abaixo (61,8 contra 65,1, −3,3 [−5,4; −1,2]). Votes supera o Permuted em +3,5 pontos no total nas duas bases, com as maiores diferenças em y = m (+7,1 em Books e +9,3 em DBLP). O Permuted também não aumenta p(m) do próprio documento em relação ao Majority (25,0 contra 25,6 em Books; 23,9 contra 24,0 em DBLP). A massa extra que ele recebe vai para as alternativas frequentes no bloco, não para a do documento.

As sementes 43 e 44 entram nestas tabelas quando terminarem na GPU.

## 3. Permutação condicional (regime Permuted)

- **Alvo:** nos 2x1 do treino de cada fold, a fração 1/3 da minoria vai para a alternativa de outro documento do mesmo bloco (M, d). Há uma permutação uniforme por bloco e fold, fixa entre as épocas, e um documento pode manter a própria alternativa. Os 3x0 e a fração 2/3 da maioria ficam iguais aos dos soft labels.
- **O que não usa:** nem a referência nem os documentos de teste. A permutação é refeita dentro do treino de cada fold.
- **Verificação, nos 10 folds das duas bases:** 3x0 e classe majoritária intactos; cada bloco mantém exatamente a mesma contagem de alternativas; nenhum documento de teste entra; duas execuções com a mesma semente dão o mesmo alvo.
- **Sementes:** a semente de treino também define a permutação, então as sementes 43 e 44 mudam as duas coisas juntas.

**Tabela 5.** Alvos de treino trocados pela permutação.

| Base | Blocos (M, d) | 2x1 no treino por fold | Alvos trocados por fold |
|---|---|---|---|
| Books | 24 | 8.620–8.687 | 68,9–70,5% |
| DBLP | 30 | 9.898–9.978 | 67,9–68,8% |

Cerca de 30% dos alvos ficam no lugar porque muitos blocos são dominados por uma alternativa. O detalhe por bloco está no CSV.

**Execução.** Nas duas bases, o mapeamento salvo pelo pod é idêntico, nos 10 folds, ao do teste local feito antes do treino. Em DBLP, a execução foi interrompida e retomada dos checkpoints, sem alterar o mapeamento.

**Tabela 11.** Macro-F1 (×100), Brier e ECE, geral e por estrato (média dos 10 folds). Diferenças pareadas por fold, com Nadeau–Bengio (1/9) e IC de 95% com Bonferroni sobre as duas bases, como na Figura 2. No Brier e no ECE, negativo favorece o primeiro regime.

| Base | Métrica | Majority | Votes | Smooth | Random | Permuted | Votes − Permuted | Permuted − Majority |
|---|---|---|---|---|---|---|---|---|
| Books | macro-F1 | 72,27 | 72,97 | 72,29 | 72,24 | 72,29 | +0,67 [−0,15; 1,50] | +0,02 [−0,90; 0,93] |
| Books | macro-F1, 3x0 | 77,83 | 78,34 | 77,87 | 77,89 | 77,75 | +0,60 [−0,21; 1,40] | −0,08 [−0,72; 0,55] |
| Books | macro-F1, 2x1 | 56,25 | 57,04 | 55,78 | 55,66 | 55,86 | +1,18 [−0,60; 2,96] | −0,39 [−2,16; 1,39] |
| Books | Brier | 0,534 | 0,451 | 0,466 | 0,454 | 0,457 | −0,006 [−0,027; 0,016] | **−0,077** [−0,125; −0,029] |
| Books | Brier, 3x0 | 0,427 | 0,382 | 0,388 | 0,379 | 0,383 | −0,001 [−0,016; 0,013] | **−0,043** [−0,070; −0,017] |
| Books | Brier, 2x1 | 0,757 | 0,595 | 0,629 | 0,612 | 0,609 | −0,015 [−0,058; 0,029] | **−0,148** [−0,242; −0,054] |
| Books | ECE | 0,251 | 0,146 | 0,135 | 0,119 | 0,136 | +0,010 [−0,017; 0,037] | **−0,115** [−0,163; −0,067] |
| Books | ECE, 3x0 | 0,203 | 0,139 | 0,126 | 0,111 | 0,126 | +0,013 [−0,009; 0,035] | **−0,076** [−0,109; −0,044] |
| Books | ECE, 2x1 | 0,353 | 0,162 | 0,161 | 0,146 | 0,162 | 0,000 [−0,044; 0,043] | **−0,190** [−0,273; −0,108] |
| DBLP | macro-F1 | 61,57 | 61,68 | 61,58 | 61,37 | 61,46 | +0,22 [−0,38; 0,82] | −0,11 [−0,93; 0,70] |
| DBLP | macro-F1, 3x0 | 68,02 | 68,12 | 68,02 | 67,73 | 67,94 | +0,18 [−0,40; 0,76] | −0,07 [−1,13; 0,98] |
| DBLP | macro-F1, 2x1 | 43,74 | 43,51 | 43,60 | 43,40 | 43,34 | +0,17 [−1,57; 1,91] | −0,40 [−1,81; 1,01] |
| DBLP | Brier | 0,689 | 0,605 | 0,601 | 0,594 | 0,592 | +0,013 [−0,020; 0,046] | **−0,097** [−0,123; −0,072] |
| DBLP | Brier, 3x0 | 0,522 | 0,482 | 0,482 | 0,476 | 0,473 | +0,009 [−0,013; 0,031] | **−0,049** [−0,060; −0,037] |
| DBLP | Brier, 2x1 | 1,026 | 0,853 | 0,843 | 0,831 | 0,832 | +0,022 [−0,034; 0,077] | **−0,195** [−0,251; −0,138] |
| DBLP | ECE | 0,334 | 0,237 | 0,231 | 0,224 | 0,225 | +0,012 [−0,018; 0,043] | **−0,110** [−0,134; −0,085] |
| DBLP | ECE, 3x0 | 0,256 | 0,204 | 0,201 | 0,194 | 0,193 | +0,011 [−0,017; 0,038] | **−0,063** [−0,079; −0,046] |
| DBLP | ECE, 2x1 | 0,494 | 0,301 | 0,290 | 0,283 | 0,289 | +0,012 [−0,029; 0,052] | **−0,204** [−0,245; −0,163] |

**Tabela 12.** Testes planejados (Nadeau–Bengio, p bilateral). A última coluna traz o p com Holm sobre os seis testes.

| Base | Teste | Diferença | IC 95% | p | p com Holm |
|---|---|---|---|---|---|
| Books | AUROC intrabloco (y = M): Votes − Permuted | +0,056 | [0,014; 0,097] | 0,0136 | 0,0544 |
| Books | AUROC intrabloco (y = M): Votes − Majority | +0,042 | [0,021; 0,064] | 0,0017 | 0,0086 |
| Books | Brier nos 2x1: Votes − Permuted | −0,015 | [−0,051; 0,022] | 0,3930 | 0,6401 |
| DBLP | AUROC intrabloco (y = M): Votes − Permuted | +0,089 | [0,011; 0,166] | 0,0292 | 0,0876 |
| DBLP | AUROC intrabloco (y = M): Votes − Majority | +0,046 | [0,025; 0,067] | 0,0008 | 0,0047 |
| DBLP | Brier nos 2x1: Votes − Permuted | +0,022 | [−0,025; 0,068] | 0,3200 | 0,6401 |

O IC do Brier na Tabela 12 não tem o ajuste de Bonferroni sobre as bases, por isso é mais estreito que o da Tabela 11.

Com Holm sobre os seis testes, só os dois contrastes Votes − Majority na AUROC continuam abaixo de 0,05. Votes − Permuted na AUROC tem p nominal abaixo de 0,05 nas duas bases (0,0136 e 0,0292), mas não resiste a Holm (0,054 e 0,088).

**Leitura.**

1. **Votes ordena melhor que o Permuted as alternativas de cada documento, mas o teste planejado não resiste a Holm.** O Permuted mantém a frequência das alternativas em cada bloco (M, d) e só desfaz o pareamento entre documento e voto. Em y = M, Votes supera o Permuted na AUROC em +0,056 (Books) e +0,089 (DBLP), com p nominal de 0,0136 e 0,0292, que passam a 0,054 e 0,088 com Holm. No A_R, que é exploratório, as diferenças são maiores e com IC longe de zero: +9,1 e +23,0 pontos (Tabelas 9 e 10). A direção é a mesma nas duas bases e é compatível com o ganho depender do pareamento real, mas, depois da correção, o teste planejado sozinho não confirma isso.
2. **O Permuted varia muito entre folds.** Sua AUROC vai de 0,76 a 0,91 em Books e de 0,74 a 0,94 em DBLP, contra 0,87–0,93 e 0,93–0,98 de Votes. Essa variação alarga o IC da diferença. Na semente 43 ela é menor, mas continua cerca do dobro da de Votes (Seção 7).
3. **Em relação ao Majority, o Permuted não melhora a ordenação.** Em Books, AUROC e A_R ficam próximos dos do Majority (−0,013 e −0,2 ponto, IC contendo zero). Em DBLP, a AUROC fica 0,043 abaixo (IC contém zero) e o A_R 10,3 pontos abaixo (IC abaixo de zero): treinar com a alternativa de outro documento chega a atrapalhar a ordenação.
4. **No top-2, Votes supera o Permuted em +3,5 pontos no total dos 2x1 nas duas bases** (Tabela 6).
5. **Boa parte do ganho de calibração aparece mesmo com a permutação.** No Brier dos 2x1, o Permuted melhora −0,148 sobre o Majority em Books e −0,195 em DBLP, contra −0,162 e −0,173 de Votes; no ECE dos 2x1, −0,190 e −0,204 contra −0,191 e −0,193. A diferença Votes − Permuted no Brier dos 2x1 é de −0,015 [−0,058; 0,029] em Books e +0,022 [−0,034; 0,077] em DBLP: os ICs contêm zero, mas não demonstram equivalência. Smooth e Random também melhoram a calibração. Isso sugere que boa parte do ganho vem de tirar massa da classe majoritária, mas não permite afirmar que a calibração independe do pareamento.
6. **A macro-F1 não separa os regimes.** Nas duas bases, todas as diferenças estão abaixo de 1,2 ponto, com IC contendo zero.

Em resumo: com Holm, os testes planejados sustentam o ganho de Votes sobre o Majority na ordenação das alternativas nas duas bases. Contra o Permuted, a direção favorece Votes nas duas bases, com diferenças grandes no A_R, mas o teste planejado da AUROC não resiste a Holm. Em calibração e macro-F1, não se detectou diferença entre Votes e Permuted, sem que isso demonstre equivalência.

## 4. Precisão das predições salvas (regimes 1–4)

Os `predictions.csv` dos quatro regimes, nas duas bases e nos dez folds, guardam as probabilidades em float32 completo: nenhum zero, e a menor probabilidade é de cerca de 10⁻⁶. Por isso log p(c) − log p(c') é a própria diferença de logits, e não é preciso exportar logits dos checkpoints antes da AUROC e da curva de temperatura.

## 5. Cobertura dos blocos para a AUROC intrabloco

Um bloco é elegível quando tem pelo menos duas alternativas distintas. No teste principal (y = M) o bloco é (M, d); na análise secundária (y fora dos dois votos) é (M, d, y). "Pares" é Σ n(c)·n(c') sobre os pares de alternativas dos blocos elegíveis.

**Tabela 3.** Cobertura por fold, y = M (mínimo–máximo nos 10 folds).

| Base | Documentos | Blocos | Blocos elegíveis | Documentos em blocos elegíveis | Pares de documentos |
|---|---|---|---|---|---|
| Books | 498–571 | 22–24 | 20–22 | 96,6–100% | 8.198–10.390 |
| DBLP | 456–509 | 25–29 | 19–26 | 95,2–99,4% | 13.715–20.628 |

**Tabela 4.** Cobertura por fold, y ∉ {M, m} (mínimo–máximo nos 10 folds).

| Base | Documentos | Blocos | Blocos elegíveis | Documentos em blocos elegíveis | Pares de documentos |
|---|---|---|---|---|---|
| Books | 112–145 | 48–59 | 16–22 | 54,9–72,3% | 67–216 |
| DBLP | 351–396 | 75–90 | 28–41 | 77,5–86,6% | 1.726–2.443 |

- No teste principal, todos os folds das duas bases têm cobertura: pelo menos 19 blocos elegíveis e mais de 95% dos documentos. Os seis testes planejados podem usar os dez folds.
- Na análise secundária, Books tem poucos pares por fold e cerca de 40% dos documentos fora de blocos elegíveis. Esse resultado fica como diagnóstico.

## 6. AUROC intrabloco e excesso de escolha A_R

**Pergunta.** O estudante identifica a alternativa específica de cada documento, ou só reproduz as confusões mais frequentes entre classes? A análise usa os 2x1 em que o dissidente erra a referência: y = M (teste principal) e y fora dos dois votos (secundário).

**Método (Seção 5.2 e Apêndice C do draft).**
- Em cada bloco (M, d), para cada par de alternativas c, c' presentes, o escore de um documento é s(i) = log p(c) − log p(c'), que é a diferença de logits.
- A AUROC do par é a probabilidade de um documento com m = c ter escore maior que um com m = c' (empate vale ½).
- Dentro do bloco, os pares de alternativas são ponderados por n(c)·n(c'). Entre blocos, a média é ponderada linearmente pelo número de documentos do bloco, e só entram blocos com pelo menos duas alternativas.
- No secundário, o bloco também fixa y: (M, d, y).
- Um viés constante a favor de uma classe e uma mudança de temperatura não alteram a AUROC; conferi isso também com dados sintéticos.
- **A_R:** a fração de documentos em que a classe de maior escore fora de M é a própria m, menos a fração esperada pela frequência das alternativas no bloco.
- Não houve nenhum par empatado.
- As diferenças são pareadas por fold, com Nadeau–Bengio (1/9) e IC de 95% sem ajuste. Os seis testes planejados recebem a correção de Holm (Tabela 12).

**Tabela 9.** AUROC intrabloco (média dos 10 folds).

| Base | Subconjunto | Majority | Votes | Smooth | Random | Permuted | Votes − Majority | Votes − Permuted |
|---|---|---|---|---|---|---|---|---|
| Books | y = M | 0,860 | **0,902** | 0,787 | 0,851 | 0,847 | **+0,042** [0,021; 0,064], p = 0,002 | **+0,056** [0,014; 0,097], p = 0,014 |
| Books | y ∉ {M, m} | 0,846 | 0,904 | 0,771 | 0,858 | 0,841 | +0,058 [−0,001; 0,117], p = 0,053 | +0,063 [−0,004; 0,130], p = 0,063 |
| DBLP | y = M | 0,911 | **0,957** | 0,786 | 0,834 | 0,868 | **+0,046** [0,025; 0,067], p < 0,001 | **+0,089** [0,011; 0,166], p = 0,029 |
| DBLP | y ∉ {M, m} | 0,835 | **0,892** | 0,759 | 0,811 | 0,831 | **+0,057** [0,020; 0,094], p = 0,007 | **+0,061** [0,006; 0,115], p = 0,033 |

**Tabela 10.** Excesso de escolha A_R (pontos percentuais).

| Base | Subconjunto | Majority | Votes | Smooth | Random | Permuted | Votes − Majority | Votes − Permuted |
|---|---|---|---|---|---|---|---|---|
| Books | y = M | 25,0 | **33,9** | 23,1 | 26,8 | 24,8 | **+8,9** [5,3; 12,5] | **+9,1** [6,0; 12,2] |
| Books | y ∉ {M, m} | 9,4 | 12,1 | 8,2 | 10,5 | 9,3 | +2,7 [−0,1; 5,5] | **+2,8** [0,2; 5,5] |
| DBLP | y = M | 31,0 | **43,7** | 24,6 | 25,6 | 20,7 | **+12,7** [9,3; 16,1] | **+23,0** [19,0; 27,0] |
| DBLP | y ∉ {M, m} | 15,1 | **18,6** | 13,1 | 13,7 | 13,2 | **+3,5** [1,3; 5,7] | **+5,4** [3,5; 7,4] |

**Leitura.**

1. **Mesmo sem supervisão da divergência, o estudante já ordena bem as alternativas.** O Majority tem AUROC de 0,86 em Books e 0,91 em DBLP em y = M, muito acima de 0,5. Boa parte de "qual alternativa o dissidente escolheria" já é previsível pelo texto.
2. **Treinar com os votos melhora essa ordenação nas duas bases, documento a documento.** Em y = M, Votes sobe a AUROC em 0,042 (Books) e 0,046 (DBLP), e o A_R em 8,9 e 12,7 pontos; na AUROC, os dois contrastes resistem a Holm (Tabela 12). Smooth e Random não melhoram e chegam a piorar, então não é efeito de suavizar o alvo. Como a AUROC é calculada dentro do bloco e não muda com viés por classe, o ganho não vem de favorecer as alternativas mais frequentes.
3. **O efeito persiste quando o dissidente erra a referência.** Em y = M, nenhuma das alternativas coincide com a referência, e o ganho aparece mesmo assim. Quando a referência está fora dos dois votos, o ganho é parecido (+0,057 nas duas bases), com IC acima de zero em DBLP e no limite em Books, onde a cobertura é menor (Tabela 4).
4. **O estudante de DBLP aprende a alternativa específica tão bem quanto o de Books, ou melhor** (AUROC de 0,957 contra 0,902 com Votes). Junto com a Seção 2, isso reforça a leitura: em DBLP o estudante aprende a divergência, mas ela recai sobretudo onde a minoria não é a referência, e por isso não vira ganho de classificação.
5. **Votes × Permuted: a direção favorece Votes nas duas bases, mas a AUROC não resiste a Holm.** O Permuted preserva a frequência das alternativas em cada bloco (M, d) e só desfaz o pareamento. Em y = M, Votes o supera em +0,056 de AUROC em Books e +0,089 em DBLP (p = 0,0136 e 0,0292; com Holm, 0,054 e 0,088), e em +9,1 e +23,0 pontos de A_R. No subconjunto secundário, a diferença na AUROC é parecida (+0,063 e +0,061), com IC no limite em Books e acima de zero em DBLP; no A_R, os ICs ficam acima de zero nas duas bases. A Seção 3 discute a variação do Permuted entre folds.

## 7. Sementes adicionais (parcial)

As sementes 43 e 44 rodam para Majority, Votes e Permuted nas duas bases. Até agora terminaram as sementes 43 e 44 do Majority e de Votes e a semente 43 do Permuted, nas duas bases. A Tabela 13 compara cada regime consigo mesmo entre sementes. A Tabela 19 traz os contrastes entre regimes por semente e consolidados: Votes − Majority nas três sementes; os contrastes com o Permuted nas sementes 42 e 43. A semente 44 do Permuted, os seis testes com Holm sobre as três sementes e as Tabelas 6 a 12 refeitas entram quando ela terminar.

**Método.** Mesmas métricas, folds e documentos de teste da semente 42.

- **Tabela 13 (variação entre sementes).** A diferença semente nova − semente 42 do mesmo regime é pareada por fold, com t pareado clássico e IC de 95% sem correção. Ela só descreve a variação entre sementes; não é um teste entre regimes.
- **Tabela 19 (contrastes entre regimes).** Primeiro, a diferença A − B dentro de cada fold e semente. Depois, a média dessas diferenças entre as sementes, dentro de cada fold. Por fim, a média e o IC sobre os 10 folds, com Nadeau–Bengio (1/9). O IC segue o das tabelas da semente 42: sem Bonferroni nos testes planejados (como na Tabela 12, com p bilateral) e na AUROC intrabloco e no A_R (como nas Tabelas 9 e 10); com Bonferroni sobre as duas bases nas demais métricas (como nas Tabelas 6 e 11). A coluna da semente 42 reproduz essas tabelas. O consolidado usa as sementes já disponíveis para os dois regimes do contraste, indicadas na última coluna. O Holm sobre os seis testes entra quando os seis tiverem as três sementes.

**Tabela 13.** Semente nova × semente 42, por regime e base já concluídos (média dos 10 folds).

| Base | Regime | Semente nova | Métrica | Semente 42 | Semente nova | Nova − 42 |
|---|---|---|---|---|---|---|
| Books | Majority | 43 | macro-F1 | 72,27 | 71,93 | −0,34 [−0,76; 0,08] |
| Books | Majority | 43 | macro-F1, 2x1 | 56,25 | 55,33 | −0,92 [−2,27; 0,44] |
| Books | Majority | 43 | Brier, 2x1 | 0,757 | 0,782 | +0,025 [−0,019; 0,069] |
| Books | Majority | 43 | ECE, 2x1 | 0,353 | 0,369 | +0,016 [−0,015; 0,047] |
| Books | Majority | 43 | Top-2 nos 2x1 (%) | 83,37 | 83,28 | −0,09 [−1,68; 1,51] |
| Books | Majority | 43 | p(m) nos 2x1 (%) | 25,61 | 25,61 | 0,00 [−0,58; 0,58] |
| Books | Majority | 43 | AUROC intrabloco (y = M) | 0,860 | 0,858 | −0,002 [−0,018; 0,013] |
| Books | Majority | 43 | A_R (y = M, pp) | 25,0 | 26,7 | +1,7 [−0,7; 4,1] |
| Books | Permuted | 43 | macro-F1 | 72,29 | 72,27 | −0,02 [−0,57; 0,54] |
| Books | Permuted | 43 | macro-F1, 2x1 | 55,86 | 56,15 | +0,29 [−1,08; 1,66] |
| Books | Permuted | 43 | Brier, 2x1 | 0,609 | 0,615 | +0,005 [−0,025; 0,035] |
| Books | Permuted | 43 | ECE, 2x1 | 0,162 | 0,172 | +0,010 [−0,022; 0,041] |
| Books | Permuted | 43 | Top-2 nos 2x1 (%) | 82,38 | 83,23 | +0,85 [−0,71; 2,41] |
| Books | Permuted | 43 | p(m) nos 2x1 (%) | 25,00 | 25,19 | +0,19 [−0,46; 0,83] |
| Books | Permuted | 43 | AUROC intrabloco (y = M) | 0,847 | 0,863 | +0,016 [−0,015; 0,047] |
| Books | Permuted | 43 | A_R (y = M, pp) | 24,8 | 25,9 | +1,1 [−1,3; 3,5] |
| Books | Votes | 43 | macro-F1 | 72,97 | 72,78 | −0,19 [−0,50; 0,13] |
| Books | Votes | 43 | macro-F1, 2x1 | 57,04 | 56,62 | −0,43 [−1,00; 0,15] |
| Books | Votes | 43 | Brier, 2x1 | 0,595 | 0,607 | +0,012 [−0,011; 0,036] |
| Books | Votes | 43 | ECE, 2x1 | 0,162 | 0,174 | +0,012 [−0,007; 0,031] |
| Books | Votes | 43 | Top-2 nos 2x1 (%) | 85,91 | 85,68 | −0,23 [−0,72; 0,26] |
| Books | Votes | 43 | p(m) nos 2x1 (%) | 28,83 | 29,15 | +0,32 [−0,27; 0,91] |
| Books | Votes | 43 | AUROC intrabloco (y = M) | 0,902 | 0,901 | −0,001 [−0,008; 0,006] |
| Books | Votes | 43 | A_R (y = M, pp) | 33,9 | 35,1 | +1,2 [−0,1; 2,6] |
| DBLP | Majority | 43 | macro-F1 | 61,57 | 61,46 | −0,12 [−0,66; 0,42] |
| DBLP | Majority | 43 | macro-F1, 2x1 | 43,74 | 42,90 | **−0,84** [−1,67; 0,00] |
| DBLP | Majority | 43 | Brier, 2x1 | 1,026 | 1,048 | +0,022 [−0,023; 0,067] |
| DBLP | Majority | 43 | ECE, 2x1 | 0,494 | 0,509 | +0,015 [−0,022; 0,053] |
| DBLP | Majority | 43 | Top-2 nos 2x1 (%) | 65,08 | 64,50 | −0,58 [−1,84; 0,68] |
| DBLP | Majority | 43 | p(m) nos 2x1 (%) | 24,04 | 24,02 | −0,02 [−0,80; 0,77] |
| DBLP | Majority | 43 | AUROC intrabloco (y = M) | 0,911 | 0,913 | +0,002 [−0,016; 0,021] |
| DBLP | Majority | 43 | A_R (y = M, pp) | 31,0 | 28,1 | −2,8 [−7,2; 1,6] |
| DBLP | Permuted | 43 | macro-F1 | 61,46 | 61,42 | −0,04 [−0,50; 0,42] |
| DBLP | Permuted | 43 | macro-F1, 2x1 | 43,34 | 42,85 | −0,49 [−1,66; 0,68] |
| DBLP | Permuted | 43 | Brier, 2x1 | 0,832 | 0,825 | −0,007 [−0,042; 0,028] |
| DBLP | Permuted | 43 | ECE, 2x1 | 0,289 | 0,279 | −0,011 [−0,034; 0,013] |
| DBLP | Permuted | 43 | Top-2 nos 2x1 (%) | 61,76 | 62,62 | +0,86 [−1,06; 2,78] |
| DBLP | Permuted | 43 | p(m) nos 2x1 (%) | 23,88 | 23,85 | −0,04 [−0,61; 0,53] |
| DBLP | Permuted | 43 | AUROC intrabloco (y = M) | 0,868 | 0,899 | +0,031 [−0,032; 0,094] |
| DBLP | Permuted | 43 | A_R (y = M, pp) | 20,7 | 23,5 | +2,8 [−0,1; 5,8] |
| DBLP | Votes | 43 | macro-F1 | 61,68 | 61,70 | +0,02 [−0,18; 0,23] |
| DBLP | Votes | 43 | macro-F1, 2x1 | 43,51 | 43,56 | +0,05 [−0,73; 0,82] |
| DBLP | Votes | 43 | Brier, 2x1 | 0,853 | 0,843 | −0,010 [−0,031; 0,011] |
| DBLP | Votes | 43 | ECE, 2x1 | 0,301 | 0,300 | −0,001 [−0,009; 0,007] |
| DBLP | Votes | 43 | Top-2 nos 2x1 (%) | 65,23 | 65,71 | +0,48 [−0,66; 1,62] |
| DBLP | Votes | 43 | p(m) nos 2x1 (%) | 29,23 | 28,71 | −0,52 [−1,37; 0,33] |
| DBLP | Votes | 43 | AUROC intrabloco (y = M) | 0,957 | 0,958 | +0,002 [−0,009; 0,013] |
| DBLP | Votes | 43 | A_R (y = M, pp) | 43,7 | 43,8 | +0,1 [−1,1; 1,3] |
| Books | Majority | 44 | macro-F1 | 72,27 | 72,15 | −0,13 [−0,59; 0,33] |
| Books | Majority | 44 | macro-F1, 2x1 | 56,25 | 56,53 | +0,28 [−1,39; 1,96] |
| Books | Majority | 44 | Brier, 2x1 | 0,757 | 0,718 | −0,039 [−0,138; 0,059] |
| Books | Majority | 44 | ECE, 2x1 | 0,353 | 0,318 | −0,035 [−0,122; 0,052] |
| Books | Majority | 44 | Top-2 nos 2x1 (%) | 83,37 | 83,60 | +0,23 [−1,91; 2,38] |
| Books | Majority | 44 | p(m) nos 2x1 (%) | 25,61 | 26,24 | +0,62 [−0,35; 1,60] |
| Books | Majority | 44 | AUROC intrabloco (y = M) | 0,860 | 0,872 | +0,012 [−0,012; 0,036] |
| Books | Majority | 44 | A_R (y = M, pp) | 25,0 | 27,5 | +2,5 [−1,6; 6,6] |
| Books | Votes | 44 | macro-F1 | 72,97 | 72,76 | −0,20 [−0,56; 0,15] |
| Books | Votes | 44 | macro-F1, 2x1 | 57,04 | 57,13 | +0,08 [−0,92; 1,09] |
| Books | Votes | 44 | Brier, 2x1 | 0,595 | 0,605 | +0,010 [−0,019; 0,039] |
| Books | Votes | 44 | ECE, 2x1 | 0,162 | 0,170 | +0,008 [−0,012; 0,028] |
| Books | Votes | 44 | Top-2 nos 2x1 (%) | 85,91 | 85,13 | −0,78 [−1,64; 0,09] |
| Books | Votes | 44 | p(m) nos 2x1 (%) | 28,83 | 28,68 | −0,15 [−0,85; 0,55] |
| Books | Votes | 44 | AUROC intrabloco (y = M) | 0,902 | 0,905 | +0,002 [−0,009; 0,014] |
| Books | Votes | 44 | A_R (y = M, pp) | 33,9 | 33,7 | −0,2 [−1,9; 1,4] |
| DBLP | Majority | 44 | macro-F1 | 61,57 | 61,49 | −0,09 [−0,48; 0,30] |
| DBLP | Majority | 44 | macro-F1, 2x1 | 43,74 | 43,96 | +0,22 [−0,86; 1,29] |
| DBLP | Majority | 44 | Brier, 2x1 | 1,026 | 0,995 | −0,032 [−0,096; 0,033] |
| DBLP | Majority | 44 | ECE, 2x1 | 0,494 | 0,466 | −0,028 [−0,082; 0,025] |
| DBLP | Majority | 44 | Top-2 nos 2x1 (%) | 65,08 | 64,34 | **−0,74** [−1,44; −0,03] |
| DBLP | Majority | 44 | p(m) nos 2x1 (%) | 24,04 | 24,53 | +0,50 [−0,47; 1,46] |
| DBLP | Majority | 44 | AUROC intrabloco (y = M) | 0,911 | 0,920 | +0,009 [−0,008; 0,025] |
| DBLP | Majority | 44 | A_R (y = M, pp) | 31,0 | 30,9 | 0,0 [−3,5; 3,5] |
| DBLP | Votes | 44 | macro-F1 | 61,68 | 61,77 | +0,08 [−0,22; 0,38] |
| DBLP | Votes | 44 | macro-F1, 2x1 | 43,51 | 43,61 | +0,10 [−0,88; 1,08] |
| DBLP | Votes | 44 | Brier, 2x1 | 0,853 | 0,844 | −0,009 [−0,038; 0,021] |
| DBLP | Votes | 44 | ECE, 2x1 | 0,301 | 0,297 | −0,004 [−0,023; 0,015] |
| DBLP | Votes | 44 | Top-2 nos 2x1 (%) | 65,23 | 66,08 | +0,86 [−0,51; 2,22] |
| DBLP | Votes | 44 | p(m) nos 2x1 (%) | 29,23 | 29,18 | −0,05 [−0,60; 0,50] |
| DBLP | Votes | 44 | AUROC intrabloco (y = M) | 0,957 | 0,955 | −0,002 [−0,010; 0,006] |
| DBLP | Votes | 44 | A_R (y = M, pp) | 43,7 | 43,0 | −0,7 [−2,1; 0,6] |

**Tabela 19.** Contrastes entre regimes por semente e consolidados (média entre sementes dentro do fold), com IC de 95%. Só os contrastes que já têm semente nova.

| Base | Contraste | Métrica | Semente 42 | Semente 43 | Semente 44 | Consolidado | Sementes no consolidado |
|---|---|---|---|---|---|---|---|
| Books | Permuted − Majority | AUROC intrabloco (y = M) | −0,013 [−0,061; 0,034] | +0,005 [−0,018; 0,029] | — | −0,004 [−0,031; 0,024] | 42 e 43 |
| Books | Permuted − Majority | A_R (y = M, pp) | −0,2 [−4,0; 3,7] | −0,8 [−3,9; 2,3] | — | −0,5 [−3,0; 2,0] | 42 e 43 |
| Books | Permuted − Majority | macro-F1 | +0,02 [−0,90; 0,93] | +0,34 [−0,36; 1,05] | — | +0,18 [−0,28; 0,64] | 42 e 43 |
| Books | Permuted − Majority | macro-F1, 2x1 | −0,39 [−2,16; 1,39] | +0,82 [−1,60; 3,24] | — | +0,22 [−1,28; 1,71] | 42 e 43 |
| Books | Permuted − Majority | Brier, 2x1 | **−0,148** [−0,242; −0,054] | **−0,168** [−0,257; −0,079] | — | **−0,158** [−0,234; −0,081] | 42 e 43 |
| Books | Permuted − Majority | ECE, 2x1 | **−0,190** [−0,273; −0,108] | **−0,197** [−0,270; −0,124] | — | **−0,193** [−0,260; −0,127] | 42 e 43 |
| Books | Permuted − Majority | Top-2 nos 2x1 (%) | −0,99 [−4,71; 2,72] | −0,06 [−1,97; 1,86] | — | −0,52 [−2,55; 1,50] | 42 e 43 |
| Books | Permuted − Majority | p(m) nos 2x1 (%) | −0,61 [−2,31; 1,09] | −0,43 [−1,65; 0,80] | — | −0,52 [−1,91; 0,87] | 42 e 43 |
| Books | Votes − Majority | AUROC intrabloco (y = M) (teste planejado) | **+0,042** [0,021; 0,064], p = 0,002 | **+0,044** [0,022; 0,065], p = 0,001 | **+0,033** [0,012; 0,054], p = 0,006 | **+0,040** [0,029; 0,051], p < 0,001 | 42 e 43 e 44 |
| Books | Votes − Majority | A_R (y = M, pp) | **+8,9** [5,3; 12,5] | **+8,4** [6,2; 10,6] | **+6,2** [1,8; 10,5] | **+7,8** [6,4; 9,3] | 42 e 43 e 44 |
| Books | Votes − Majority | macro-F1 | +0,69 [−0,12; 1,50] | **+0,84** [0,51; 1,18] | +0,61 [−0,20; 1,43] | **+0,72** [0,27; 1,16] | 42 e 43 e 44 |
| Books | Votes − Majority | macro-F1, 2x1 | +0,79 [−1,03; 2,61] | +1,28 [−0,12; 2,69] | +0,59 [−1,79; 2,98] | **+0,89** [0,04; 1,74] | 42 e 43 e 44 |
| Books | Votes − Majority | Brier, 2x1 | **−0,162** [−0,251; −0,074] | **−0,175** [−0,275; −0,075] | **−0,113** [−0,218; −0,009] | **−0,150** [−0,210; −0,091] | 42 e 43 e 44 |
| Books | Votes − Majority | ECE, 2x1 | **−0,191** [−0,261; −0,120] | **−0,195** [−0,278; −0,111] | **−0,148** [−0,240; −0,055] | **−0,178** [−0,224; −0,131] | 42 e 43 e 44 |
| Books | Votes − Majority | Top-2 nos 2x1 (%) | +2,54 [−0,38; 5,46] | **+2,40** [0,01; 4,79] | +1,53 [−0,55; 3,60] | **+2,16** [0,51; 3,80] | 42 e 43 e 44 |
| Books | Votes − Majority | p(m) nos 2x1 (%) | **+3,21** [1,48; 4,95] | **+3,54** [2,40; 4,67] | **+2,44** [1,04; 3,84] | **+3,06** [2,10; 4,03] | 42 e 43 e 44 |
| Books | Votes − Permuted | AUROC intrabloco (y = M) (teste planejado) | **+0,056** [0,014; 0,097], p = 0,014 | **+0,038** [0,015; 0,062], p = 0,005 | — | **+0,047** [0,024; 0,070], p = 0,001 | 42 e 43 |
| Books | Votes − Permuted | A_R (y = M, pp) | **+9,1** [6,0; 12,2] | **+9,2** [6,2; 12,1] | — | **+9,1** [7,1; 11,1] | 42 e 43 |
| Books | Votes − Permuted | macro-F1 | +0,67 [−0,15; 1,50] | +0,50 [−0,05; 1,06] | — | **+0,59** [0,15; 1,02] | 42 e 43 |
| Books | Votes − Permuted | macro-F1, 2x1 | +1,18 [−0,60; 2,96] | +0,46 [−1,44; 2,37] | — | +0,82 [−0,70; 2,34] | 42 e 43 |
| Books | Votes − Permuted | Brier, 2x1 (teste planejado) | −0,015 [−0,051; 0,022], p = 0,393 | −0,007 [−0,030; 0,016], p = 0,484 | — | −0,011 [−0,029; 0,007], p = 0,198 | 42 e 43 |
| Books | Votes − Permuted | ECE, 2x1 | 0,000 [−0,044; 0,043] | +0,002 [−0,024; 0,028] | — | +0,001 [−0,021; 0,023] | 42 e 43 |
| Books | Votes − Permuted | Top-2 nos 2x1 (%) | **+3,53** [1,17; 5,89] | **+2,46** [0,76; 4,15] | — | **+2,99** [1,36; 4,63] | 42 e 43 |
| Books | Votes − Permuted | p(m) nos 2x1 (%) | **+3,83** [2,15; 5,50] | **+3,96** [3,32; 4,60] | — | **+3,89** [2,91; 4,88] | 42 e 43 |
| DBLP | Permuted − Majority | AUROC intrabloco (y = M) | −0,043 [−0,115; 0,029] | −0,014 [−0,048; 0,020] | — | −0,028 [−0,060; 0,003] | 42 e 43 |
| DBLP | Permuted − Majority | A_R (y = M, pp) | **−10,3** [−15,4; −5,2] | **−4,6** [−9,2; −0,1] | — | **−7,5** [−9,3; −5,6] | 42 e 43 |
| DBLP | Permuted − Majority | macro-F1 | −0,11 [−0,93; 0,70] | −0,03 [−0,77; 0,71] | — | −0,07 [−0,50; 0,35] | 42 e 43 |
| DBLP | Permuted − Majority | macro-F1, 2x1 | −0,40 [−1,81; 1,01] | −0,05 [−1,69; 1,58] | — | −0,23 [−0,90; 0,45] | 42 e 43 |
| DBLP | Permuted − Majority | Brier, 2x1 | **−0,195** [−0,251; −0,138] | **−0,224** [−0,282; −0,166] | — | **−0,209** [−0,254; −0,165] | 42 e 43 |
| DBLP | Permuted − Majority | ECE, 2x1 | **−0,204** [−0,245; −0,163] | **−0,230** [−0,282; −0,178] | — | **−0,217** [−0,253; −0,181] | 42 e 43 |
| DBLP | Permuted − Majority | Top-2 nos 2x1 (%) | **−3,32** [−5,40; −1,24] | −1,88 [−3,85; 0,09] | — | **−2,60** [−4,09; −1,11] | 42 e 43 |
| DBLP | Permuted − Majority | p(m) nos 2x1 (%) | −0,15 [−1,61; 1,31] | −0,17 [−1,30; 0,96] | — | −0,16 [−1,17; 0,85] | 42 e 43 |
| DBLP | Votes − Majority | AUROC intrabloco (y = M) (teste planejado) | **+0,046** [0,025; 0,067], p < 0,001 | **+0,045** [0,030; 0,061], p < 0,001 | **+0,035** [0,014; 0,057], p = 0,005 | **+0,042** [0,030; 0,054], p < 0,001 | 42 e 43 e 44 |
| DBLP | Votes − Majority | A_R (y = M, pp) | **+12,7** [9,3; 16,1] | **+15,6** [11,9; 19,4] | **+12,0** [7,4; 16,6] | **+13,5** [11,1; 15,9] | 42 e 43 e 44 |
| DBLP | Votes − Majority | macro-F1 | +0,11 [−0,48; 0,70] | +0,25 [−0,19; 0,69] | +0,28 [−0,48; 1,04] | +0,21 [−0,19; 0,61] | 42 e 43 e 44 |
| DBLP | Votes − Majority | macro-F1, 2x1 | −0,23 [−1,68; 1,21] | +0,65 [−1,06; 2,37] | −0,35 [−2,57; 1,87] | +0,02 [−1,22; 1,26] | 42 e 43 e 44 |
| DBLP | Votes − Majority | Brier, 2x1 | **−0,173** [−0,234; −0,113] | **−0,205** [−0,263; −0,147] | **−0,150** [−0,234; −0,067] | **−0,176** [−0,222; −0,130] | 42 e 43 e 44 |
| DBLP | Votes − Majority | ECE, 2x1 | **−0,193** [−0,240; −0,146] | **−0,209** [−0,250; −0,167] | **−0,168** [−0,246; −0,091] | **−0,190** [−0,226; −0,153] | 42 e 43 e 44 |
| DBLP | Votes − Majority | Top-2 nos 2x1 (%) | +0,15 [−1,97; 2,27] | +1,21 [−1,09; 3,51] | +1,74 [−0,37; 3,86] | +1,03 [−0,55; 2,62] | 42 e 43 e 44 |
| DBLP | Votes − Majority | p(m) nos 2x1 (%) | **+5,20** [3,49; 6,91] | **+4,69** [2,97; 6,42] | **+4,65** [3,40; 5,90] | **+4,85** [3,86; 5,83] | 42 e 43 e 44 |
| DBLP | Votes − Permuted | AUROC intrabloco (y = M) (teste planejado) | **+0,089** [0,011; 0,166], p = 0,029 | **+0,059** [0,025; 0,094], p = 0,004 | — | **+0,074** [0,042; 0,106], p < 0,001 | 42 e 43 |
| DBLP | Votes − Permuted | A_R (y = M, pp) | **+23,0** [19,0; 27,0] | **+20,3** [18,0; 22,6] | — | **+21,7** [19,6; 23,7] | 42 e 43 |
| DBLP | Votes − Permuted | macro-F1 | +0,22 [−0,38; 0,82] | +0,28 [−0,36; 0,93] | — | +0,25 [−0,17; 0,68] | 42 e 43 |
| DBLP | Votes − Permuted | macro-F1, 2x1 | +0,17 [−1,57; 1,91] | +0,71 [−0,90; 2,31] | — | +0,44 [−0,99; 1,87] | 42 e 43 |
| DBLP | Votes − Permuted | Brier, 2x1 (teste planejado) | +0,022 [−0,025; 0,068], p = 0,320 | +0,019 [−0,010; 0,048], p = 0,177 | — | +0,020 [−0,007; 0,047], p = 0,121 | 42 e 43 |
| DBLP | Votes − Permuted | ECE, 2x1 | +0,012 [−0,029; 0,052] | +0,022 [−0,004; 0,047] | — | +0,017 [−0,009; 0,042] | 42 e 43 |
| DBLP | Votes − Permuted | Top-2 nos 2x1 (%) | **+3,47** [0,25; 6,69] | **+3,09** [0,29; 5,89] | — | **+3,28** [1,07; 5,49] | 42 e 43 |
| DBLP | Votes − Permuted | p(m) nos 2x1 (%) | **+5,35** [4,46; 6,23] | **+4,86** [3,36; 6,37] | — | **+5,11** [4,33; 5,88] | 42 e 43 |

**Leitura.**

1. **Cada regime fica próximo de si mesmo entre sementes (Tabela 13).** Das 80 diferenças da tabela, só duas têm IC fora de zero, ambas pequenas e no Majority de DBLP: o macro-F1 nos 2x1 na semente 43 (−0,84 ponto, com limite superior do IC praticamente em zero, −0,002; p = 0,0496) e o top-2 nos 2x1 na semente 44 (−0,74 [−1,44; −0,03]). O macro-F1 geral do Majority varia no máximo 0,3 ponto entre as três sementes. As oito diferenças do Permuted na semente 43 têm IC contendo zero.
2. **Votes varia ainda menos que o Majority entre sementes.** Da semente 42 para a 43 e para a 44, a AUROC intrabloco de Votes muda −0,001 e +0,002 em Books e +0,002 e −0,002 em DBLP; o Brier nos 2x1, +0,012 e +0,010 em Books e −0,010 e −0,009 em DBLP; o macro-F1, −0,19 e −0,20 ponto em Books e +0,02 e +0,08 em DBLP. Todos os ICs contêm zero.
3. **Votes − Majority se repete nas sementes 43 e 44 (Tabela 19).** O teste planejado da AUROC intrabloco dá +0,044 e +0,033 em Books e +0,045 e +0,035 em DBLP, contra +0,042 e +0,046 na semente 42; todos com IC fora de zero e positivos nos 10 folds. A diferença menor na semente 44 vem do Majority, que nessa semente teve a AUROC mais alta das três (0,872 e 0,920); Votes fica em 0,905 e 0,955, como nas outras sementes. Consolidado nas três sementes: +0,040 [0,029; 0,051] em Books e +0,042 [0,030; 0,054] em DBLP, ambos com p < 0,001. O A_R (+7,8 e +13,5 pontos), o Brier nos 2x1 (−0,150 e −0,176), o ECE nos 2x1 (−0,178 e −0,190) e o p(m) nos 2x1 (+3,1 e +4,9) também se repetem, com IC fora de zero nas três sementes.
4. **Mudanças com o consolidado.** Em Books, o macro-F1 de Votes − Majority, que tinha IC contendo zero na semente 42 (+0,69 [−0,12; 1,50]), fica com IC acima de zero no consolidado das três sementes (+0,72 [0,27; 1,16], positivo nos 10 folds); sozinha, a semente 43 também fica acima de zero (+0,84) e a 44 não (+0,61). O top-2 nos 2x1 (+2,16 [0,51; 3,80]) e o macro-F1 nos 2x1 (+0,89 [0,04; 1,74]) também ficam com IC acima de zero no consolidado. Em DBLP, macro-F1 e top-2 continuam com IC contendo zero; o top-2 nos 2x1 consolidado é +1,03 [−0,55; 2,62], contra +0,15 na semente 42 (+1,21 na 43 e +1,74 na 44).
5. **Contrastes com o Permuted na semente 43 (Tabela 19).** Votes − Permuted repete a direção da semente 42 com IC mais estreito. No teste planejado da AUROC intrabloco, +0,038 [0,015; 0,062] em Books e +0,059 [0,025; 0,094] em DBLP (p = 0,005 e 0,004), positivo nos 10 folds; consolidado nas sementes 42 e 43, +0,047 [0,024; 0,070] e +0,074 [0,042; 0,106] (p = 0,001 e < 0,001). O A_R se repete (+9,2 e +20,3 pontos; consolidado +9,1 e +21,7). O outro teste planejado, Brier nos 2x1 Votes − Permuted, continua com IC contendo zero (−0,007 e +0,019; consolidado −0,011 [−0,029; 0,007] e +0,020 [−0,007; 0,047]). Contra o Majority, o Permuted repete o ganho de calibração (Brier nos 2x1 −0,168 e −0,224, contra −0,175 e −0,205 de Votes na mesma semente) e não melhora a ordenação. Em DBLP, o A_R consolidado do Permuted fica 7,5 pontos abaixo do Majority [−9,3; −5,6], e o top-2 nos 2x1, 2,6 abaixo [−4,1; −1,1]. Em Books, o macro-F1 de Votes − Permuted fica com IC acima de zero no consolidado (+0,59 [0,15; 1,02]), embora não em cada semente sozinha. Holm sobre os seis testes só com a semente 44.
6. **O Permuted varia menos entre folds na semente 43.** A AUROC intrabloco por fold vai de 0,81 a 0,90 em Books e de 0,83 a 0,94 em DBLP (desvio-padrão entre folds 0,029 e 0,031), contra 0,76–0,91 e 0,74–0,94 na semente 42 (0,049 e 0,070). Ainda assim, varia cerca do dobro de Votes (0,015 e 0,011) e do Majority (0,020 e 0,018) na mesma semente. Como a semente define também a permutação, parte dessa variação pode vir do sorteio dos alvos.
7. **A variação do Majority entre as três sementes é menor que as diferenças Votes − Majority nas métricas centrais**, comparando a amplitude das médias (maior − menor) com o consolidado:
   - AUROC intrabloco (y = M): amplitude de 0,014 em Books e 0,009 em DBLP, contra +0,040 e +0,042;
   - A_R: 2,5 e 2,8 pontos, contra +7,8 e +13,5;
   - Brier nos 2x1: 0,064 e 0,054, contra −0,150 e −0,176 (a calibração é a métrica que mais varia entre sementes; ECE nos 2x1: 0,051 e 0,044);
   - top-2 nos 2x1: 0,3 e 0,7 ponto, contra +2,2 e +1,0. Em DBLP, a variação do Majority no top-2 é da mesma ordem que a diferença consolidada.

   A variação do Permuted entre as sementes 42 e 43 também é pequena na média (AUROC intrabloco +0,016 em Books e +0,031 em DBLP, IC contendo zero).
8. **p(m) quando y está fora dos dois votos.** A diferença Votes − Majority nesse grupo varia entre sementes: +2,6, +0,9 e +2,0 pontos em Books; +5,3, +4,2 e +2,9 em DBLP. A variação vem sobretudo do Majority (Books: 21,2, 23,2 e 22,5; DBLP: 23,9, 24,2 e 25,8), enquanto Votes fica estável (Books: 23,7 a 24,6; DBLP: 28,4 a 29,2). A diferença é positiva nas três sementes das duas bases, com magnitude que depende da semente do Majority.
9. **No CSV completo, outras diferenças isoladas entre sementes do mesmo regime têm IC fora de zero**, sem correção para as várias métricas e grupos. No Majority, semente 43: em Books, top-1 nos 2x1 (−1,1 ponto), top-1 e p(m) quando y = m (−1,9 e −1,5) e p(m) quando y está fora dos dois votos (+2,0); em DBLP, top-2 quando y = M (−0,8). No Majority, semente 44: em Books, p(m) e A_R quando y está fora dos dois votos (+1,4 e +2,0); em DBLP, p(m) quando y está fora dos dois votos (+2,0). Em Votes, semente 43: A_R quando y está fora dos dois votos em Books (+1,2) e macro-F1 nos 3x0 em DBLP (−0,19); semente 44: nenhuma. No Permuted, semente 43: AUROC intrabloco quando y está fora dos dois votos em Books (+0,047). Todas são pequenas e sem direção comum entre as bases.

## 8. Interação top-2 (exploratória)

Análise exploratória, separada da família dos seis testes planejados (Tabela 12): não entra no Holm e não usa treino novo. Pergunta se a vantagem de top-2 de um regime sobre outro nos 2x1 se concentra nos documentos em que algum voto das LLMs coincide com a referência.

**Método.**

- **Grupos.** Nos 2x1 do teste, "algum voto = y" junta y = M e y = m (algum voto das LLMs coincide com a referência); "nenhum voto = y" são os documentos em que as três LLMs erraram a referência; "todos os 2x1" junta os dois.
- **Ponderação dentro do fold.** O top-2 de "algum voto = y" é calculado sobre todos os documentos do grupo no fold, o que equivale à média de y = M e y = m ponderada pelo número de documentos de cada um.
- **Contrastes.** Para cada fold e semente, a diferença de top-2 A − B (em pontos) em cada grupo. A interação é a diferença em "algum voto = y" menos a diferença em "nenhum voto = y", no mesmo fold.
- **Intervalos.** Média dos 10 folds, erro-padrão de Nadeau–Bengio (razão teste/treino 1/9), t com 9 graus de liberdade e IC de 95% com Bonferroni sobre as duas bases, como na Figura 2. Não há ajuste entre os três contrastes e os quatro grupos.
- **Sementes.** Primeiro as diferenças dentro de cada fold e semente; depois, a média entre sementes dentro de cada fold; por fim, o IC sobre os 10 folds. Os resultados por semente continuam no CSV.

**Conferência.** O script de reprodução enviado reproduz os seis testes da Tabela 12 e as suas próprias saídas de top-2. Em paralelo, o top-2 de cada grupo foi recalculado direto das predições salvas e dos votos das LLMs, sem passar pelas tabelas. Os dois cálculos coincidem em todos os folds, contrastes e intervalos (diferença máxima da ordem de 10⁻¹⁴ ponto). Também foram conferidos:

- os pesos dos grupos somam 1 e são os mesmos nos três regimes em cada fold;
- o grupo "algum voto = y" calculado por documento é igual à média ponderada de y = M e y = m;
- "algum" e "nenhum", ponderados, recompõem "todos os 2x1".

Uma média simples de y = M e y = m, sem ponderar, mudaria o top-2 do grupo em até 3,9 pontos na semente 42.

**Tabela 14.** Diferença de top-2 nos 2x1 (pontos), por grupo, com IC de 95% e o número de folds com diferença positiva entre parênteses. Linhas "média de": média das diferenças entre as sementes indicadas, dentro de cada fold.

| Base | Contraste | Semente | Algum voto = y | Nenhum voto = y | Todos os 2x1 | Interação (algum − nenhum) |
|---|---|---|---|---|---|---|
| Books | Votes − Permuted | 42 | **+4,06** [1,44; 6,69] (10/10) | 0,00 [−4,69; 4,69] (6/10) | **+3,53** [1,17; 5,89] (10/10) | +4,06 [−1,37; 9,49] (8/10) |
| Books | Votes − Permuted | 43 | **+2,58** [0,86; 4,31] (10/10) | +1,43 [−3,40; 6,26] (9/10) | **+2,46** [0,76; 4,15] (10/10) | +1,16 [−3,77; 6,08] (6/10) |
| Books | Votes − Permuted | média de 42 e 43 | **+3,32** [1,62; 5,03] (10/10) | +0,71 [−3,56; 4,99] (7/10) | **+2,99** [1,36; 4,63] (10/10) | +2,61 [−1,86; 7,08] (9/10) |
| Books | Votes − Majority | 42 | **+3,29** [0,75; 5,82] (10/10) | −2,39 [−10,44; 5,67] (3/10) | +2,54 [−0,38; 5,46] (9/10) | +5,67 [−1,17; 12,52] (9/10) |
| Books | Votes − Majority | 43 | **+2,90** [1,12; 4,67] (10/10) | −0,93 [−8,36; 6,49] (4/10) | **+2,40** [0,01; 4,79] (9/10) | +3,83 [−2,29; 9,95] (7/10) |
| Books | Votes − Majority | 44 | +2,36 [−0,23; 4,95] (9/10) | −3,81 [−8,72; 1,09] (1/10) | +1,53 [−0,55; 3,60] (9/10) | +6,17 [−0,11; 12,45] (9/10) |
| Books | Votes − Majority | média de 42 e 43 e 44 | **+2,85** [1,50; 4,19] (10/10) | −2,38 [−7,41; 2,66] (3/10) | **+2,16** [0,51; 3,80] (9/10) | **+5,22** [0,91; 9,54] (10/10) |
| Books | Permuted − Majority | 42 | −0,78 [−4,42; 2,87] (4/10) | −2,39 [−8,08; 3,30] (2/10) | −0,99 [−4,71; 2,72] (4/10) | +1,61 [−2,39; 5,61] (5/10) |
| Books | Permuted − Majority | 43 | +0,31 [−1,37; 1,99] (6/10) | −2,36 [−8,66; 3,94] (2/10) | −0,06 [−1,97; 1,86] (5/10) | +2,67 [−3,23; 8,58] (7/10) |
| Books | Permuted − Majority | média de 42 e 43 | −0,23 [−2,33; 1,86] (5/10) | −2,37 [−6,51; 1,77] (1/10) | −0,52 [−2,55; 1,50] (4/10) | +2,14 [−1,92; 6,20] (9/10) |
| DBLP | Votes − Permuted | 42 | **+5,48** [1,70; 9,26] (10/10) | −0,39 [−3,11; 2,33] (4/10) | **+3,47** [0,25; 6,69] (8/10) | **+5,87** [3,25; 8,49] (10/10) |
| DBLP | Votes − Permuted | 43 | **+4,60** [1,82; 7,37] (10/10) | +0,17 [−4,66; 5,00] (4/10) | **+3,09** [0,29; 5,89] (9/10) | +4,43 [−0,37; 9,22] (8/10) |
| DBLP | Votes − Permuted | média de 42 e 43 | **+5,04** [2,53; 7,54] (10/10) | −0,11 [−2,97; 2,75] (4/10) | **+3,28** [1,07; 5,49] (10/10) | **+5,15** [2,11; 8,19] (10/10) |
| DBLP | Votes − Majority | 42 | **+2,43** [0,42; 4,44] (9/10) | **−4,22** [−7,51; −0,94] (0/10) | +0,15 [−1,97; 2,27] (5/10) | **+6,66** [3,62; 9,70] (10/10) |
| DBLP | Votes − Majority | 43 | **+3,74** [1,95; 5,53] (10/10) | −3,66 [−9,76; 2,44] (2/10) | +1,21 [−1,09; 3,51] (7/10) | **+7,40** [0,92; 13,88] (9/10) |
| DBLP | Votes − Majority | 44 | **+2,99** [0,40; 5,58] (9/10) | −0,68 [−4,03; 2,66] (4/10) | +1,74 [−0,37; 3,86] (8/10) | +3,67 [−0,44; 7,79] (8/10) |
| DBLP | Votes − Majority | média de 42 e 43 e 44 | **+3,05** [1,49; 4,62] (10/10) | **−2,86** [−5,28; −0,43] (1/10) | +1,03 [−0,55; 2,62] (9/10) | **+5,91** [3,65; 8,17] (10/10) |
| DBLP | Permuted − Majority | 42 | −3,05 [−6,21; 0,11] (1/10) | **−3,84** [−5,33; −2,34] (0/10) | **−3,32** [−5,40; −1,24] (0/10) | +0,79 [−2,81; 4,38] (6/10) |
| DBLP | Permuted − Majority | 43 | −0,86 [−3,67; 1,96] (3/10) | **−3,83** [−7,38; −0,27] (1/10) | −1,88 [−3,85; 0,09] (1/10) | +2,97 [−2,03; 7,97] (7/10) |
| DBLP | Permuted − Majority | média de 42 e 43 | −1,95 [−4,24; 0,34] (1/10) | **−3,83** [−5,87; −1,80] (0/10) | **−2,60** [−4,09; −1,11] (0/10) | +1,88 [−1,51; 5,27] (7/10) |

**Leitura.**

1. **Votes − Permuted: o ganho de top-2 está onde algum voto acerta a referência.** Ele é de +4,06 em Books e +5,48 em DBLP, positivo nos 10 folds das duas bases. Onde nenhum voto acerta, a diferença fica perto de zero (0,00 e −0,39). Em DBLP, a interação é +5,87 [3,25; 8,49], positiva nos 10 folds. Em Books, a interação tem a mesma direção (+4,06), mas o IC contém zero (−1,37 a 9,49): o grupo em que nenhum voto acerta tem poucos documentos por fold em Books (13,4% dos 2x1) e varia muito entre folds.
2. **Votes − Majority: a interação mistura ganho e perda.** Votes ganha onde algum voto acerta (+3,29 em Books, +2,43 em DBLP) e perde onde nenhum acerta (−2,39 e −4,22). Em DBLP, a perda tem IC fora de zero e aparece nos 10 folds. Por isso, a interação de +6,66 em DBLP não vem só do ganho onde algum voto acerta.
3. **Onde nenhum voto acerta, a perda em relação ao Majority é comum a Votes e Permuted.** Em DBLP, os dois ficam abaixo do Majority nesse grupo em todos os 10 folds (−4,22 e −3,84). Como a diferença Votes − Permuted nesse grupo é perto de zero, essa perda acompanha o espalhamento de massa para a minoria e não depende do pareamento entre documento e alternativa. O efeito do pareamento aparece só onde algum voto acerta.
4. **Permuted − Majority:** em DBLP, o Permuted perde top-2 nos três grupos (total −3,32 [−5,40; −1,24]), com interação perto de zero (+0,79). Em Books, todos os ICs contêm zero.
5. **Votes − Majority nas sementes 43 e 44 mantém a direção da semente 42.** O ganho onde algum voto acerta é +2,90 e +2,36 em Books e +3,74 e +2,99 em DBLP. A perda onde nenhum voto acerta varia mais entre sementes (Books: −0,93 e −3,81; DBLP: −3,66 e −0,68; todos com IC contendo zero). Consolidada nas três sementes, a interação é +5,91 [3,65; 8,17] em DBLP e +5,22 [0,91; 9,54] em Books, positiva nos 10 folds das duas bases; em Books, o IC passa a ficar acima de zero. Em DBLP, a perda onde nenhum voto acerta continua com IC abaixo de zero no consolidado (−2,86 [−5,28; −0,43]), mas é menor que na semente 42 (−4,22), e o total fica em +1,03 [−0,55; 2,62].
6. **Contrastes com o Permuted na semente 43.** Votes − Permuted repete o ganho onde algum voto acerta (+2,58 em Books e +4,60 em DBLP, positivo nos 10 folds das duas bases), e a diferença onde nenhum voto acerta continua perto de zero (+1,43 e +0,17). A interação é +1,16 [−3,77; 6,08] em Books e +4,43 [−0,37; 9,22] em DBLP. Consolidada nas sementes 42 e 43, é +5,15 [2,11; 8,19] em DBLP (10/10 folds) e +2,61 [−1,86; 7,08] em Books. No Permuted − Majority, a perda onde nenhum voto acerta em DBLP se repete (−3,84 e −3,83 nas sementes 42 e 43), e o total consolidado é −2,60 [−4,09; −1,11]; em Books, os ICs continuam contendo zero.
7. **Por ser exploratória**, a análise não altera as conclusões dos seis testes planejados. Os ICs têm Bonferroni só sobre as duas bases. A semente 44 do Permuted entra quando terminar.

## 9. Validação humana: DBLP (coleta fechada)

A coleta de DBLP fechou na 10ª rodada. Books ainda está em coleta e entra nesta seção quando fechar.

**Método.**

- **Grupos.** A: as três LLMs concordam entre si e divergem da referência. B: 2x1 em que a minoria é a referência (m = y) e M é a maioria das LLMs. C: as três LLMs concordam com a referência. Cada documento é avaliado por três pessoas, às cegas.
- **Regra de parada.** A coleta vai até 20/12 ou até a 10ª rodada, o que vier primeiro, sempre com rodadas completas. Um grupo para antes quando a margem de erro (meia-largura do IC de 95%) do acerto da referência fica em até 5%. Só entram documentos completos das rodadas fechadas.
- **Estimador.** Proporções estratificadas pela classe da referência (peso de cada classe = tamanho dela no grupo), com IC de 95%; na variância das proporções, pseudo-contagem k = 0,25.
- **Desfechos (Tabela 16).** São os do painel: referência correta, erro de rótulo na referência (os avaliadores ficam com o rótulo das LLMs), ambiguidade genuína (os dois rótulos têm apoio), desacordo não resolvido e informação insuficiente. Em cada grupo, somam 100%.
- **Apoio (Tabela 17).** Um rótulo tem apoio quando pelo menos dois avaliadores distintos o escolhem, como primeira escolha ou como "outro rótulo possível". A diferença pareada D = apoio(m) − apoio(M) é calculada por documento (vale 0 quando os dois ou nenhum têm apoio), com a variância amostral de D em cada classe.
- **Concordância.** κ de Fleiss e acordo unânime sobre a primeira escolha dos três avaliadores. A comparação entre períodos usa as rodadas 1–4 (60 documentos por grupo) e as rodadas seguintes até o fim da coleta do grupo.

**Tabela 15.** Coleta e concordância por grupo (DBLP).

| Grupo | Definição | Documentos avaliados | Fim da coleta | Margem final do acerto da referência | κ de Fleiss | Acordo unânime |
|---|---|---|---|---|---|---|
| A | as três LLMs concordam e divergem da referência | 90 | parou na rodada 7 (margem ≤ 5%) | 4,9% | 0,445 | 31,1% |
| B | 2x1 com a minoria = referência (m = y) | 135 | limite de 10 rodadas | 7,3% | 0,278 | 17,8% |
| C | as três LLMs concordam com a referência | 135 | limite de 10 rodadas | 5,6% | 0,626 | 52,6% |

**Tabela 16.** Desfechos por grupo (DBLP), em %, com IC de 95%. Em B, "referência correta" significa que os avaliadores ficam com a minoria das LLMs.

| Grupo | Referência correta | Erro de rótulo na referência | Ambiguidade genuína | Desacordo não resolvido | Informação insuficiente |
|---|---|---|---|---|---|
| A | 5,6 [0,7; 10,5] | 66,8 [57,5; 76,0] | 4,3 [0,0; 9,0] | 4,5 [0,0; 9,7] | 18,8 [11,0; 26,7] |
| B | 27,3 [20,3; 34,3] | 21,7 [15,0; 28,3] | 9,3 [4,3; 14,4] | 21,4 [14,4; 28,4] | 20,3 [13,9; 26,7] |
| C | 85,1 [79,2; 91,1] | 2,2 [0,0; 5,3] | 4,4 [0,6; 8,2] | 3,7 [0,0; 7,4] | 4,6 [0,7; 8,5] |

**Tabela 17.** Grupo B (DBLP): apoio humano à minoria m (= referência) e à maioria M das LLMs.

| Medida (grupo B) | Estimativa (%) | IC 95% |
|---|---|---|
| Só a minoria m (= referência) tem apoio | 30,3 | [23,2; 37,3] |
| Só a maioria M tem apoio | 24,6 | [17,5; 31,6] |
| As duas têm apoio | 8,6 | [3,7; 13,4] |
| Nenhuma tem apoio | 36,6 | [29,1; 44,1] |
| Apoio à minoria m | 38,8 | [31,6; 46,1] |
| Apoio à maioria M | 33,2 | [25,5; 40,8] |
| Diferença pareada: apoio(m) − apoio(M) | +5,7 | [−6,0; 17,4] |

**Tabela 18.** Rodadas 1–4 × rodadas finais (DBLP).

| Grupo | Período | Documentos | κ de Fleiss | Acordo unânime | Apoio(m) − apoio(M), só no grupo B (pontos, IC 95%) |
|---|---|---|---|---|---|
| A | rodadas 1–4 | 60 | 0,427 | 28,3% | — |
| A | rodadas 5–7 | 30 | 0,475 | 36,7% | — |
| B | rodadas 1–4 | 60 | 0,374 | 26,7% | +8,6 [−11,0; 28,2] |
| B | rodadas 5–10 | 75 | 0,185 | 10,7% | +4,1 [−11,0; 19,2] |
| C | rodadas 1–4 | 60 | 0,603 | 50,0% | — |
| C | rodadas 5–10 | 75 | 0,643 | 54,7% | — |

**Leitura.**

1. **A regra de parada funcionou como previsto.** O grupo A atingiu o critério na rodada 7 (margem de 4,9%, com 90 documentos). B e C chegaram ao limite de 10 rodadas com 135 documentos cada e margens de 7,3% e 5,6%, acima dos 5%.
2. **Quando as três LLMs divergem da referência (grupo A), a referência raramente está certa.** Os avaliadores apontam erro de rótulo na referência em 66,8% [57,5; 76,0] dos documentos, e a referência só é confirmada em 5,6% [0,7; 10,5]. Outros 18,8% ficam como informação insuficiente.
3. **Quando as três LLMs concordam com a referência (grupo C), ela é confirmada em 85,1% [79,2; 91,1]**, com só 2,2% de erro de rótulo.
4. **No grupo B, os avaliadores se dividem entre a minoria e a maioria.** A minoria (= referência) tem apoio em 38,8% [31,6; 46,1] dos documentos e a maioria em 33,2% [25,5; 40,8]. A diferença pareada é +5,7 [−6,0; 17,4]: não se detecta diferença, o que não demonstra equivalência. Em 36,6% dos documentos nenhuma das duas tem apoio, e em 8,6% as duas têm. Nos desfechos, B se espalha por referência correta (27,3%), erro de rótulo (21,7%), desacordo não resolvido (21,4%) e informação insuficiente (20,3%).
5. **B é o grupo mais difícil também para os humanos.** O κ é 0,278, contra 0,445 em A e 0,626 em C.
6. **Rodadas 1–4 × finais.** O κ fica estável ou sobe um pouco em A (0,427 → 0,475) e em C (0,603 → 0,643), e cai em B (0,374 → 0,185). Como A e C foram avaliados pelas mesmas pessoas no mesmo período e não caem, a queda em B parece vir dos documentos das rodadas finais desse grupo, e não de cansaço dos avaliadores. A diferença pareada do apoio em B tem IC contendo zero nos dois períodos (+8,6 e +4,1), sem mudança de direção.
