# Diagnóstico do voto minoritário (2x1): Books, DBLP e AGNews

Item 1 do pedido do orientador: testar se a classe escolhida pela LLM dissidente nos casos 2x1 carrega sinal específico do documento, além das confusões típicas entre pares de classes. O teste compara o voto da minoria com a referência, sob dois controles de permutação. Só CPU; nenhum resultado existente foi alterado.

## 0. Fontes e convenções

- **Anotação:** rodada final **sem** restrição de rótulos (não é a anotação de 2 fases / Top-3): `books/2026-09-13_07-19-54`, `dblp/2026-09-13_18-46-30` e `agnews/2026-10-08_02-20-35`, arquivo `annotations.csv`.
- **Entrada do script:** `data/results/mq/voto_minoritario/votos.csv`, uma linha por texto.
  - `doc_id` = `text_id`; `reference` = rótulo do benchmark; `qwen`, `deepseek`, `llama` = coluna `<modelo>_consensus` (Qwen3-8B, DeepSeek-R1-8B, Llama 3.1-8B).
  - Rótulos pelo índice da classe, nos votos e na referência. Resposta inválida = -1, com a mesma conversão do notebook RQ1–RQ3.
- **Execução:** `python scripts/Catizani_voto_minoritario.py votos.csv --permutations 999 --seed 42 -o diagnostico.csv`.
- **Saídas:** `data/results/mq/voto_minoritario/diagnostico.csv` e `diagnostico_por_dissidente.csv`.
- **Escala:** proporções em 0–1, como no script. Nos 2x1 válidos, M é a classe da maioria, m a da minoria e y a referência.
  - `lift` = P(m = y) − esperança de P(m = y) sob a permutação.
  - `recuperacao` = P(m = y | M ≠ y).
  - `brier_perm_menos_real` = quanto o Brier dos alvos de treino (2/3 para M, 1/3 para m) piora quando m é permutado.
- **Controles:**
  - *maioria*: m é permutado entre os 2x1 que têm a mesma classe majoritária M.
  - *maioria × dissidente*: m é permutado entre os 2x1 com a mesma M **e** o mesmo modelo dissidente.
- **p_unilateral:** com 999 permutações, o menor valor possível é 1/1000 = 0,001. Em todas as linhas nenhuma permutação igualou o nº observado de acertos da minoria. Os p-valores não têm ajuste por múltiplos testes (convenção do script).

## 1. Contagens por dataset

Fonte: `votos.csv`, conferido com a Tabela 2.3 do `relatorio_resultados_rq1_rq3.md`. A Tabela 2.3 trata -1 como rótulo, e "c/ voto inválido" é uma contagem à parte, que se sobrepõe às demais:

| Dataset | Textos | 3x0 | 2x1 | 1x1x1 | c/ voto inválido |
|---|---|---|---|---|---|
| Books | 33.594 | 23.007 | 9.778 | 809 | 211 |
| DBLP | 38.053 | 25.823 | 11.176 | 1.054 | 161 |
| AGNews | 127.600 | 114.596 | 12.665 | 339 | 283 |

Os quatro números batem com a Tabela 2.3 nos três datasets.

O script separa as categorias de forma disjunta (colunas `n_voto_invalido`, `n_3x0`, `n_2x1`, `n_1x1x1` do `diagnostico.csv`). Primeiro saem os textos com algum voto inválido, depois classifica-se o resto. A diferença para a Tabela 2.3 é só onde caem esses textos:

| Dataset | Textos | Voto inválido | 3x0 válido | 2x1 válido | 1x1x1 válido | Inválidos dentro de 2x1 / 1x1x1 (Tabela 2.3) |
|---|---|---|---|---|---|---|
| Books | 33.594 | 211 | 23.007 | 9.610 | 766 | 168 / 43 |
| DBLP | 38.053 | 161 | 25.823 | 11.045 | 1.024 | 131 / 30 |
| AGNews | 127.600 | 283 | 114.596 | 12.403 | 318 | 262 / 21 |

- 3x0 válido = 3x0 da Tabela 2.3, porque nenhum texto teve -1 nos três votos.
- 2x1 válido = 2x1 da Tabela 2.3 − inválidos dentro de 2x1; o mesmo vale para o 1x1x1.
- Nenhuma referência é inválida (`n_ref_invalida` = 0).

## 2. Por dataset e controle

Fonte: `diagnostico.csv`.

| Dataset | Controle | n_2x1 | p_minoria_ref | p_minoria_ref_perm | lift | recuperacao | recuperacao_perm | lift_recuperacao | brier_perm_menos_real | p_unilateral |
|---|---|---|---|---|---|---|---|---|---|---|
| Books | maioria | 9.610 | 0,310 | 0,090 | 0,221 | 0,699 | 0,202 | 0,497 | 0,147 | 0,001 |
| Books | maioria × dissidente | 9.610 | 0,310 | 0,114 | 0,197 | 0,699 | 0,256 | 0,443 | 0,131 | 0,001 |
| DBLP | maioria | 11.045 | 0,219 | 0,091 | 0,127 | 0,390 | 0,163 | 0,227 | 0,085 | 0,001 |
| DBLP | maioria × dissidente | 11.045 | 0,219 | 0,100 | 0,119 | 0,390 | 0,178 | 0,212 | 0,079 | 0,001 |
| AGNews | maioria | 12.403 | 0,360 | 0,224 | 0,136 | 0,851 | 0,530 | 0,321 | 0,090 | 0,001 |
| AGNews | maioria × dissidente | 12.403 | 0,360 | 0,234 | 0,126 | 0,851 | 0,552 | 0,299 | 0,084 | 0,001 |

**Leitura:** há sinal específico do documento acima dos dois controles nos três datasets.
- A minoria acerta a referência bem mais do que a permutação prevê: o lift é 0,221 (Books), 0,127 (DBLP) e 0,136 (AGNews) no controle por maioria, com p = 0,001.
- Fixar também o modelo dissidente reduz o lift só de 0,008 a 0,024, e ele continua com p = 0,001.
- Ou seja, o sinal não se explica pelas confusões típicas entre pares de classes nem por qual modelo diverge.

## 3. Por modelo dissidente

Fonte: `diagnostico_por_dissidente.csv`. A entrada é `votos_por_dissidente.csv`: só os 2x1 válidos, separados pelo modelo que diverge.

Dentro de um único dissidente, os dois controles formam os mesmos estratos. Por isso a tabela traz uma linha por dissidente: os valores das duas linhas do CSV são idênticos.

| Dataset | Dissidente | n_2x1 | p_minoria_ref | p_minoria_ref_perm | lift | recuperacao | recuperacao_perm | lift_recuperacao | brier_perm_menos_real | p_unilateral |
|---|---|---|---|---|---|---|---|---|---|---|
| Books | Qwen3 | 2.064 | 0,518 | 0,215 | 0,303 | 0,814 | 0,338 | 0,476 | 0,202 | 0,001 |
| Books | DeepSeek-R1 | 4.900 | 0,144 | 0,059 | 0,085 | 0,512 | 0,210 | 0,302 | 0,056 | 0,001 |
| Books | Llama 3.1 | 2.646 | 0,457 | 0,136 | 0,321 | 0,766 | 0,228 | 0,538 | 0,214 | 0,001 |
| DBLP | Qwen3 | 1.785 | 0,303 | 0,147 | 0,156 | 0,484 | 0,235 | 0,249 | 0,104 | 0,001 |
| DBLP | DeepSeek-R1 | 3.604 | 0,204 | 0,122 | 0,082 | 0,360 | 0,216 | 0,144 | 0,055 | 0,001 |
| DBLP | Llama 3.1 | 5.656 | 0,202 | 0,071 | 0,131 | 0,375 | 0,131 | 0,243 | 0,087 | 0,001 |
| AGNews | Qwen3 | 2.471 | 0,412 | 0,254 | 0,158 | 0,889 | 0,549 | 0,340 | 0,105 | 0,001 |
| AGNews | DeepSeek-R1 | 4.612 | 0,255 | 0,153 | 0,102 | 0,820 | 0,492 | 0,328 | 0,068 | 0,001 |
| AGNews | Llama 3.1 | 5.320 | 0,427 | 0,294 | 0,133 | 0,851 | 0,586 | 0,265 | 0,089 | 0,001 |

**Leitura:** o sinal aparece qualquer que seja o modelo que diverge (p = 0,001 nas nove linhas), mas a força dele depende de quem diverge. A assimetria está dentro do par Qwen3/DeepSeek-R1.
- **DeepSeek-R1 dissidente:** o lift é o menor nos três datasets (Books 0,085; DBLP 0,082; AGNews 0,102).
- **Qwen3 dissidente:** o lift é alto em todos (0,303; 0,156; 0,158), o maior em DBLP e AGNews.
- **Llama 3.1 dissidente**, isto é, com o par Qwen3/DeepSeek-R1 na maioria: o lift é o maior em Books (0,321) e intermediário em DBLP e AGNews.

## 4. Alterações no script e autoteste

- **Nenhuma alteração.** O formato de entrada do script já servia: os dados foram adaptados na montagem do `votos.csv` (índices de classe, -1 como inválido). Por isso não foi criado o `Catizani_voto_minoritario_original.py`; o `scripts/Catizani_voto_minoritario.py` é o original.
- A quebra por dissidente foi feita filtrando a entrada, sem mexer no script.
  - Em `votos_por_dissidente.csv` ficam só os 2x1 válidos, com `dataset` = `<base>_<dissidente>`.
  - A soma de `n_2x1` dos três dissidentes é igual ao `n_2x1` do dataset nos três casos.
- **`--self-test`:** "Autoteste aprovado. Esperanças e Brier conferidos por enumeração exata." (Python 3.11.9).
