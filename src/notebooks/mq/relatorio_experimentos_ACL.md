# Resultados dos experimentos

Este relatório junta os resultados dos experimentos em andamento e é atualizado a cada item concluído. A anotação é a rodada final sem restrição de rótulos: `books/2026-09-13_07-19-54`, `dblp/2026-09-13_18-46-30` e `agnews/2026-10-08_02-20-35`. Nos 2x1 válidos, M é a classe da maioria, m a da minoria, d o modelo dissidente e y a referência (benchmark).

## Andamento

| Tarefa | Concluído | Falta |
|---|---|---|
| Permutação condicional preservando o dissidente | Implementada e testada (Tabela 5). Concluída nas duas bases: Seção 3, Tabelas 11 e 12 e colunas do Permuted nas Tabelas 6, 8, 9 e 10 | — |
| Sementes adicionais (Majority, Votes e Permuted) | Semente 43 do Majority em Books (Seção 7, Tabela 13) | Votes e Permuted da semente 43 em Books; os três regimes da semente 43 em DBLP; a semente 44 nas duas bases; depois, consolidar as sementes dentro de cada fold, mantendo os resultados individuais por semente, e refazer as Tabelas 6 a 12 |
| Minoria × maioria por dissidente, nas três bases | Tabela 1 | — |
| Precisão das predições salvas | Seção 4: probabilidades completas, sem necessidade de exportar logits | — |
| Cobertura dos blocos para a AUROC intrabloco | Tabelas 3 e 4 | — |
| 2x1 por referência = maioria / minoria / nenhuma | Os cinco regimes nas duas bases (Tabelas 2, 6, 7 e 8) | Sementes adicionais |
| AUROC intrabloco e A_R | Os cinco regimes nas duas bases, incluindo Votes × Permuted (Tabelas 9 e 10) | Sementes adicionais |
| Nadeau–Bengio e os seis testes planejados | Correção usada nas Tabelas 6 e 8 a 12; os seis testes planejados com Holm (Tabela 12) | Figura 2 refeita com Nadeau–Bengio |
| IC pareado do apoio humano à maioria e à minoria | Cálculo pronto e conferido com os dados parciais (reproduz as Tabelas 4 e 8 do draft) | Fechamento da validação (20/12 ou 10ª rodada); depois, os ICs pareados finais, o κ final e a comparação entre as rodadas iniciais e as finais |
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
| 13 | §7 | Sementes adicionais | A semente 43 do Majority em Books fica próxima da 42 em todas as métricas da tabela, com todos os ICs da diferença contendo zero. As comparações entre regimes esperam Votes e Permuted na semente 43. | Apêndice D (Replication) | `data/results_new/mq/resultados_rq6/sementes_diferenca_vs_42.csv`, `sementes_medias.csv` e, por fold e semente, `sementes_folds.csv` |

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

São as ocorrências 2x1 nos folds de teste usados pelos regimes. Em DBLP, 17 ocorrências a menos que na Tabela 1 por causa da exclusão das 43 duplicatas entre treino e teste.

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
2. **O Permuted varia muito entre folds.** Sua AUROC vai de 0,76 a 0,91 em Books e de 0,74 a 0,94 em DBLP, contra 0,87–0,93 e 0,93–0,98 de Votes. Essa variação alarga o IC da diferença. As sementes 43 e 44 vão mostrar se ela é própria do regime.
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

As sementes 43 e 44 rodam para Majority, Votes e Permuted nas duas bases. Até agora terminou a semente 43 do Majority em Books. As comparações entre regimes com as sementes novas (Votes − Majority, Votes − Permuted e os seis testes planejados) dependem de Votes e Permuted na mesma semente e entram quando eles terminarem. Depois, as sementes são consolidadas pela média dentro de cada fold, e os resultados individuais por semente continuam no CSV.

**Método.** Mesmas métricas, folds e documentos de teste da semente 42. A diferença semente nova − semente 42 é pareada por fold, com t pareado clássico e IC de 95% sem correção. Ela só descreve a variação entre sementes do mesmo regime; não é um teste entre regimes.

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

**Leitura.**

1. **No Majority de Books, a semente 43 fica próxima da 42 em todas as métricas da tabela**, com todos os ICs da diferença contendo zero: macro-F1 71,93 contra 72,27, AUROC intrabloco 0,858 contra 0,860 e top-2 nos 2x1 83,28 contra 83,37.
2. **A AUROC do Majority, referência do teste 1, varia pouco entre sementes** (−0,002 [−0,018; 0,013]), bem menos que a diferença Votes − Majority da semente 42 (+0,042). A estabilidade dessa diferença, porém, só pode ser avaliada quando Votes terminar na semente 43.
3. **No CSV completo, três diferenças isoladas têm IC fora de zero**, sem correção para as várias métricas e grupos: top-1 nos 2x1 (−1,1 ponto), p(m) quando y = m (−1,5) e p(m) quando y está fora dos dois votos (+2,0).
