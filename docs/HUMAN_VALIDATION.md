# Validação humana

Três avaliadores por dataset auditam, em rodadas, uma amostra dos votos das LLMs em relação ao rótulo do benchmark, sem nunca ver o rótulo do benchmark nem os votos dos modelos. O sistema sorteia a amostra, disponibiliza essa amostra em um pequeno app web, consolida as respostas, estima proporções ponderadas por classe com intervalos de confiança e decide, depois de cada rodada, se um grupo precisa de mais documentos.

Código: `src/systems/human_validation_system/`. Configurações: `src/config/human_validation.py`. Ponto de entrada: `src/run_human_validation.py`.

O artigo audita Books e DBLP. Os resultados usam as rodadas 1–7 em Books e as rodadas 1–10 em DBLP.

## Conteúdo

- [Protocolo](#protocolo)
- [Rodando a interface web](#rodando-a-interface-web)
- [Implantação](#implantação)
- [Saídas](#saídas)
- [Fluxo com planilhas (legado)](#fluxo-com-planilhas-legado)
- [Análise pareada de suporte](#análise-pareada-de-suporte)
- [Testes](#testes)

## Protocolo

### Base de amostragem

A entrada é o arquivo de consenso de uma execução de anotação, `<results>/<dataset>/<date>/consensus/dataset_consenso.csv`. Ele precisa ter três colunas `<model>_consensus`, além de `ground_truth`, `resolved_annotation`, `text_id` e `text`. Documentos com qualquer voto inválido (`-1`) são descartados. Os demais caem em três grupos (`sampling/agreement_grouper.py`):

| Grupo | Votos | Significado |
|---|---|---|
| A | unânime, os três diferentes do rótulo do benchmark | os modelos concordam em outro rótulo |
| B | dividido, só o dissidente coincide com o rótulo do benchmark | a maioria errou o rótulo do benchmark |
| C | unânime, os três iguais ao rótulo do benchmark | controle |

Os outros padrões (todos diferentes, voto dividido com a maioria no rótulo do benchmark, voto dividido sem ninguém nele) ficam fora da base.

Antes de qualquer sorteio, os exemplos do guia são retirados do conjunto: para cada classe, 3 textos curtos do grupo C (no quantil de 25% de tamanho ou abaixo dele), escolhidos por um hash com semente (`sampling/guide_example_selector.py`). Isso dá 24 exemplos em Books e 30 em DBLP.

### Rodadas

- Um estrato é um par (grupo, classe do benchmark). Cada estrato tem uma fila fixa ordenada por `sha256("<seed>|<dataset>|amostragem|<text_id>")`, então o sorteio não depende da ordem das linhas nem das versões das bibliotecas (`sampling/seeded_hasher.py`).
- A rodada 1 sorteia 30 documentos por grupo, alocados proporcionalmente ao tamanho de cada classe, com pelo menos 2 por classe (`sampling/proportional_allocator.py`).
- As rodadas seguintes sorteiam 30 documentos divididos igualmente entre os grupos que ainda não pararam: 10, 15 ou 30 por grupo.
- A amostragem é sem reposição: cada rodada pega os próximos documentos de cada fila (`sampling/incremental_sampler.py`).
- Dentro de uma rodada, os documentos são embaralhados entre os grupos, e os três avaliadores veem a mesma ordem.
- Cada rodada fica gravada em um registro append-only (ledger), `amostragem.json` (`sampling/sampling_ledger.py`). O registro guarda a semente, o sha256 do CSV de origem, os tamanhos dos estratos `N_h` e a alocação e os documentos de cada rodada. Ele se recusa a continuar se a semente ou o arquivo de origem mudar, e cada nova rodada refaz as anteriores para conferi-las.

### Julgamentos

Cada avaliador responde cada documento em duas etapas:

1. Escolhe o melhor rótulo na lista de classes, ou a opção "Não é possível decidir com este texto".
2. Diz se outro rótulo também poderia ser justificado de forma razoável e, se sim, qual.

Os avaliadores podem revisar as respostas até a rodada fechar. Os documentos levam só um ID anônimo (`BK-XXXXXXXX`, `DB-XXXXXXXX`).

### Desfechos

Um rótulo tem **suporte** quando pelo menos dois avaliadores diferentes o escolheram em qualquer uma das etapas. Há **maioria dos avaliadores** quando pelo menos duas primeiras escolhas coincidem. O **rótulo de comparação** é o rótulo majoritário dos modelos nos grupos A e B. No grupo C, é a classe com mais suporte, sem contar a escolha da maioria e a opção "Não é possível decidir" (empates vão para o maior código de classe).

As regras abaixo são aplicadas em ordem, e a primeira que se aplicar decide (`estimation/situation_classifier.py`):

| # | Nome no código | Nome no artigo | Regra |
|---|---|---|---|
| 1 | `insufficient_information` | Insufficient information | a maioria escolheu "Não é possível decidir" |
| 2 | `unresolved_disagreement` | Unresolved disagreement | três primeiras escolhas diferentes |
| 3 | `genuine_ambiguity` | Ambiguity | há maioria e o rótulo oposto tem suporte |
| 4 | `benchmark_correct` | Benchmark label endorsed | a maioria escolheu o rótulo do benchmark |
| 5 | `benchmark_mislabeling` | Benchmark label rejected | a maioria escolheu outra classe |

O rótulo oposto é o rótulo de comparação quando a maioria escolheu o rótulo do benchmark; caso contrário, é o próprio rótulo do benchmark.

Indicadores extras, que não mudam o desfecho:
- `new_class_accepted`: uma classe que não é o rótulo do benchmark, o dos modelos, o da maioria nem o de comparação tem suporte.
- `third_class_majority`: nos grupos A e B, a maioria não escolheu nem o rótulo do benchmark nem o dos modelos.
- A divisão do suporte nos documentos em que o rótulo do benchmark e o dos modelos diferem: `support_reference_only`, `support_llm_only`, `support_both` e `support_neither`.

### Estimação e parada

Os estratos são as classes do benchmark dentro de um grupo (`estimation/stratified_estimator.py`). Sendo `N_h` o tamanho do estrato e `n_h` a amostra acumulada:

- θ̂ = Σ w_h x_h / n_h, com w_h = N_h / Σ N_j sobre os estratos com pelo menos um documento amostrado.
- A variância usa uma pseudocontagem k = 0,25: p̃_h = (x_h + k) / (n_h + 2k) e V̂ = Σ w_h² p̃_h(1 − p̃_h) / n_h. A correção afeta só a variância.
- Margem de erro: 1,96 √V̂. O intervalo é truncado em [0, 1].

A estatística de parada conta em `x_h` os documentos em que pelo menos dois avaliadores deram o rótulo do benchmark como primeira escolha. `n_h` também inclui os documentos sem maioria. Depois de cada rodada completa, um grupo para quando n ≥ 30 e a margem de erro é no máximo 0,05 (`estimation/pipeline.py`). Cada desfecho da tabela acima é estimado do mesmo jeito, com a sua própria contagem no lugar de `x_h`.

A pseudocontagem foi escolhida simulando o procedimento sequencial (`poetry run python -m scripts.simulate_pseudo_count`).

O κ de Fleiss é calculado sobre as primeiras escolhas dos documentos completos, no geral e separado em rodadas 1–4 e da 5 em diante (`estimation/inter_rater_agreement.py`).

### Configurações

Todas em `src/config/human_validation.py`:

| Configuração | Valor | Significado |
|---|---|---|
| `HUMAN_VALIDATION_SEED` | 42 | semente de todos os hashes |
| `INITIAL_ROUND_SIZE` | 30 | documentos por grupo na rodada 1 |
| `INCREMENT_SIZE` | 10 | documentos por grupo nas rodadas seguintes, antes da redistribuição |
| `REDISTRIBUTE_STOPPED_QUOTA` | `True` | as vagas dos grupos que pararam vão para os grupos ativos |
| `MIN_PER_CLASS_FIRST_ROUND` | 2 | mínimo por classe na rodada 1 |
| `MIN_SAMPLE_FOR_STOPPING` | 30 | não há parada abaixo desse tamanho de amostra |
| `MOE_THRESHOLD` | 0.05 | margem de erro para parar |
| `CONFIDENCE_LEVEL` | 0.95 | nível do intervalo |
| `VARIANCE_PSEUDO_COUNT` | 0.25 | k da variância |
| `KAPPA_SPLIT_ROUND` | 5 | o κ também é reportado antes desta rodada e a partir dela |
| `EXAMPLES_PER_CLASS` | 3 | exemplos do guia por classe |
| `EVALUATORS_BY_DATASET` | 3 logins anônimos por dataset | `books_1`…`books_3`, `dblp_1`…`dblp_3` |
| `REVIEW_WINDOW_MINUTES` | 5 | tempo de revisão depois que o último avaliador termina; 0 desliga o fechamento automático |
| `AUTO_START_NEXT_ROUND` | `True` | abre a próxima rodada automaticamente |
| `INTERFACE_PORT` | 8001 | porta do app web |

`CLASS_DEFINITIONS` e `GUIDE_NOTES` guardam as descrições das classes e os avisos mostrados aos avaliadores.

## Rodando a interface web

O app é FastAPI com HTML/JS puro. As telas são em português.

- **Avaliadores** (`/avaliar`) entram com seu login e código. Veem só a rodada aberta do próprio dataset, respondem nas duas etapas e podem revisar até a rodada fechar. Cada resposta é salva na hora.
- **Administrador** (`/admin`) envia o arquivo de consenso, abre rodadas, acompanha o progresso de cada avaliador, vê o painel por rodada e baixa a planilha consolidada.

As rotas dos avaliadores nunca devolvem o rótulo do benchmark, os votos dos modelos, o grupo nem a classe.

### Ambiente

Crie um `.env` na raiz do repositório (nunca faça commit dele):

```env
HV_ADMIN_CODE=<code>
HV_EVALUATOR_BOOKS_1_CODE=<code>
HV_EVALUATOR_BOOKS_2_CODE=<code>
HV_EVALUATOR_BOOKS_3_CODE=<code>
HV_EVALUATOR_DBLP_1_CODE=<code>
HV_EVALUATOR_DBLP_2_CODE=<code>
HV_EVALUATOR_DBLP_3_CODE=<code>

# Opcional: nomes dos avaliadores, mostrados só na tela do administrador
# HV_EVALUATOR_BOOKS_1_NAME=<nome>

# Só no Docker ou no servidor (localmente vêm do run_human_validation.py)
HV_EXPERIMENT_BOOKS=<annotation-run-date>
HV_EXPERIMENT_DBLP=<annotation-run-date>
HV_RESULTS_DIR=/app/data/results
```

| Variável | Padrão | Significado |
|---|---|---|
| `HV_EXPERIMENT_<DATASET>` | nenhum | execução de anotação (pasta da data) usada para esse dataset |
| `HV_RESULTS_DIR` | `data/results` | raiz dos resultados de anotação |
| `HV_ADMIN_CODE` | obrigatório | código do administrador |
| `HV_EVALUATOR_<LOGIN>_CODE` | obrigatório | um código por login de avaliador |
| `HV_EVALUATOR_<LOGIN>_NAME` | o login | nome do avaliador, mostrado só na tela do administrador; os nomes ficam fora do repositório |
| `HV_DB_PATH` | `<parent of results>/validacao_humana/validacao_humana.db` | arquivo SQLite |
| `HV_INCREMENT_SIZE` | 10 | incremento por grupo |
| `HV_NOTIFY_EMAIL` | nenhum | quem recebe o e-mail de rodada fechada |
| `HV_RESEND_API_KEY`, `HV_RESEND_FROM` | nenhum | e-mail via Resend (HTTPS) |
| `HV_SMTP_USER`, `HV_SMTP_PASSWORD`, `HV_SMTP_HOST`, `HV_SMTP_PORT` | host do Gmail, 587 | e-mail via SMTP |

Na inicialização, o app confere os códigos e aponta qualquer variável que esteja faltando.

### Execução local

Em `src/run_human_validation.py`, defina `mode = "interface"` e as datas das execuções de anotação em `experiments`. Depois rode, a partir da raiz do repositório:

```bash
poetry run python -m src.run_human_validation
```

O app sobe em `http://localhost:8001`.

### Ciclo de vida de uma rodada

1. Rode o consenso da execução de anotação (`src/run_consensus.py`) uma única vez, antes da rodada 1. Não rode de novo depois: o registro confere o sha256 do arquivo.
2. Em `/admin`, envie o `dataset_consenso.csv` de cada dataset e clique em **Iniciar primeira rodada**.
3. Os avaliadores respondem em `/avaliar`.
4. Quando o último avaliador termina, todos têm `REVIEW_WINDOW_MINUTES` para revisar; qualquer edição reinicia a janela. Uma verificação em segundo plano fecha a rodada em cerca de 30 s depois que a janela acaba. O administrador também pode clicar em **Fechar rodada**.
5. O fechamento de uma rodada:
   - é recusado se algum avaliador tiver documentos pendentes;
   - trava as respostas;
   - reestima todas as rodadas até ali com as regras atuais;
   - guarda as métricas acumuladas;
   - regrava a planilha consolidada;
   - abre a próxima rodada para os grupos que não pararam, se a automação estiver ligada;
   - envia o e-mail.

Outras ações do administrador:
- **Recalcular métricas** reestima as rodadas fechadas com as regras atuais.
- As chaves de automação ligam ou desligam a abertura e o fechamento automáticos.
- O reinício move os dados de um dataset para `validacao_humana/_backup/<dataset>_<date>_<timestamp>/` antes de apagá-los.

Cada data de execução de anotação tem as suas próprias rodadas, então execuções de teste nunca se misturam com as finais.

### Notificação por e-mail

No fechamento, o app manda por e-mail a duração da rodada, a métrica principal de cada grupo e se a próxima rodada foi aberta. Com `HV_RESEND_API_KEY` definida, ele usa o Resend via HTTPS; isso é obrigatório em hosts que bloqueiam SMTP, como o plano Hobby do Railway. Caso contrário, usa SMTP com STARTTLS. Sem credenciais, o aviso vai só para o log. Uma falha no e-mail nunca impede o fechamento.

### Rotas

| Método | Caminho | Quem chama |
|---|---|---|
| GET | `/`, `/avaliar`, `/admin` | público (as páginas redirecionam se não houver sessão) |
| GET | `/api/saude`, `/api/versao` | público (saúde, versão dos assets) |
| POST | `/api/login` | público |
| GET | `/api/usuarios` | público (logins dos avaliadores para a tela de login) |
| GET | `/api/avaliacao/datasets` | avaliador |
| GET | `/api/avaliacao/{dataset}/opcoes` | avaliador (classes, descrições, exemplos) |
| GET | `/api/avaliacao/{dataset}/proximo` | avaliador (próximo documento sem resposta) |
| GET | `/api/avaliacao/{dataset}/respostas` | avaliador (as próprias respostas) |
| GET | `/api/avaliacao/{dataset}/documentos/{id_anonimo}` | avaliador |
| PUT | `/api/avaliacao/{dataset}/respostas/{id_anonimo}` | avaliador (salva ou revisa uma resposta) |
| GET | `/api/admin/status` | admin |
| POST | `/api/admin/{dataset}/rodadas` | admin (abre a próxima rodada) |
| POST | `/api/admin/{dataset}/fechar` | admin (fecha a rodada) |
| POST | `/api/admin/{dataset}/recalcular` | admin (recalcula) |
| GET, PUT | `/api/admin/automacao` | admin (chaves de automação) |
| PUT | `/api/admin/{dataset}/consenso` | admin (envia o CSV de consenso) |
| GET | `/api/admin/{dataset}/painel` | admin (painel) |
| GET | `/api/admin/{dataset}/planilha` | admin (download da planilha) |
| POST | `/api/admin/reiniciar`, `/api/admin/{dataset}/reiniciar` | admin (reinício, com confirmação) |

A autenticação usa um bearer token emitido no login.

## Implantação

O app guarda o estado em SQLite e roda o fechamento automático no próprio processo, então precisa rodar como **uma única instância**.

### Railway

O `railway.toml` faz o build do `docker/Dockerfile.validacao`, uma imagem enxuta só com as dependências da validação, e verifica a saúde em `/api/saude`.

1. Crie um projeto a partir do repositório e selecione a branch.
2. Adicione um volume montado em `/app/data`. Ele guarda os arquivos de consenso, o banco, as rodadas e as planilhas.
3. Defina as variáveis de [Ambiente](#ambiente), com `HV_RESULTS_DIR=/app/data/results` e `HV_RESEND_API_KEY` para o e-mail.
4. Gere um domínio público.
5. Em `/admin`, envie o arquivo de consenso de cada dataset e inicie a rodada 1. Mande a cada avaliador o endereço e só o código dele.

### Máquina virtual

1. Clone o repositório e crie o `.env`.
2. Copie `data/results/<dataset>/<date>/consensus/dataset_consenso.csv` de cada dataset. Se já existirem rodadas, copie também `data/validacao_humana/`, que inclui o banco.
3. Suba com `docker compose -f docker/docker-compose.validacao.yml up -d --build`. A porta é `HV_PORT` (padrão 8001).
4. Para ter HTTPS sem domínio, um túnel como `cloudflared tunnel --url http://localhost:8001` dá um endereço público temporário.

### Backups

Tudo fica em `data/validacao_humana/`, ao lado de `data/results/`. Copie essa pasta com frequência, de preferência com o servidor parado ou com `sqlite3 validacao_humana.db ".backup copy.db"`. Baixe a planilha consolidada em `/admin` depois de cada rodada.

## Saídas

```
data/validacao_humana/
  validacao_humana.db                     # SQLite: rodadas, documentos, respostas, sessões, configurações, métricas
  _backup/                                # dados movidos para cá pelos reinícios
  <dataset>/<date>/
    amostragem.json                       # registro da amostragem (ledger)
    exemplos_guia.csv, guia_avaliador.md  # exemplos do guia e guia do avaliador
    rodada_XX/documentos_rodada.csv       # documentos da rodada XX
    rodada_XX/gabarito.csv                # gabarito (rótulo do benchmark, votos dos modelos, grupo)
    estimativas/                          # estimativas (veja abaixo)
    validacao_consolidada_<dataset>.xlsx  # planilha consolidada
```

O banco nunca guarda o gabarito, e as respostas têm só os logins anônimos.

`estimativas/`:
- `estimativa_ate_rodada_XX.csv`: uma linha por grupo e métrica, com n, θ̂, variância, margem de erro, intervalo, κ, concordância e status de parada.
- `estratos_ate_rodada_XX.csv`: `N_h`, `n_h`, θ̂_h, variância e peso por estrato.
- `documentos_ate_rodada_XX.csv`: rótulo humano, desfecho e suporte de cada documento.
- `historico.csv`: uma linha por rodada.
- `metricas_por_rodada.csv`: métricas acumuladas por rodada.

Abas da planilha consolidada:
- `respostas_individuais`: todas as respostas.
- `consolidado_documentos`: consolidação por documento, com o gabarito.
- `resumo`: estimativas até a última rodada.
- `historico`: uma linha por rodada.

## Fluxo com planilhas (legado)

Antes do app web, as rodadas eram feitas com planilhas. O `src/run_human_validation.py` ainda tem dois modos para isso:

- `mode = "rodada"` sorteia a próxima rodada (ou regera a rodada `round_number`). Grava os arquivos da rodada e uma `planilha_avaliacao_<login>.xlsx` por avaliador.
- `mode = "estimativa"` lê as planilhas preenchidas e grava `estimativas/`.

Não rode `estimativa` em rodadas coletadas pelo app web: essas rodadas não têm planilhas, então todo documento contaria como pendente e as estimativas seriam sobrescritas. Para dados do app web, use **Recalcular métricas** em `/admin`.

## Análise pareada de suporte

O `analysis/paired_support.py` mede, no grupo B, com que frequência os avaliadores dão suporte ao rótulo do dissidente, m, em comparação com o rótulo da maioria, M. Ele reporta as proporções estratificadas de só m, só M, ambos e nenhum, além da diferença pareada entre o suporte a m e o suporte a M, no geral e por período (rodadas 1–4 contra da 5 em diante). Ele lê a planilha consolidada e o registro (ledger) e é usado por `src/notebooks/mq/validacao_apoio_pareado.ipynb`.

## Testes

```bash
poetry run pytest tests/human_validation_system
```

Os testes usam um arquivo de consenso sintético e cobrem:
- o ciclo de vida da rodada, incluindo que rodadas incompletas nunca fecham e que as respostas travam no fechamento;
- a regra da maioria e os cinco desfechos, com casos de fronteira;
- que nenhuma rota, página ou tabela de avaliador expõe rótulos, votos ou grupos;
- o envio e o travamento do consenso, a janela de revisão, a automação, o reinício, a planilha, o painel e o e-mail.
