# API REST

Um servidor FastAPI executa anotação, anotação binária, consenso e fine-tuning como jobs. Os corpos das requisições são os mesmos arquivos JSON usados pelos scripts, então um experimento passa de um para o outro sem mudanças.

O app de validação humana é um servidor separado; veja [Validação humana](HUMAN_VALIDATION.md#rotas).

## Conteúdo

- [Fila de jobs](#fila-de-jobs)
- [Subindo o servidor](#subindo-o-servidor)
- [Rotas](#rotas)
- [Exemplos](#exemplos)
- [Cancelamento](#cancelamento)
- [Observações](#observações)

## Fila de jobs

A anotação, a anotação binária e o fine-tuning usam a GPU, e cada job já se paraleliza até ocupar a memória da GPU (por exemplo, `max_concurrent_texts` textos ao mesmo tempo numa anotação). Por isso os jobs rodam **um de cada vez, nunca em paralelo**. Os três tipos dividem uma única fila: duas anotações nunca rodam juntas, nem dois fine-tunings, nem uma anotação e um fine-tuning. Um fine-tuning enviado durante uma anotação espera a anotação terminar, e vice-versa.

- A API só valida a requisição, guarda o status do job e o coloca numa única fila FIFO no Redis (`status: "queued"`).
- Um processo worker separado (`python -m src.api.worker`) pega o próximo job, executa e registra o progresso. Uma trava no Redis impede que um segundo worker consuma a mesma fila.
- Dá para enviar vários experimentos de uma vez. Cada um fica `queued` até o anterior terminar.
- O status dos jobs fica no Redis, então sobrevive a reinícios da API e do worker.
- Antes de cada fine-tuning, o worker descarrega os modelos do Ollama da memória da GPU.
- O consenso é curto e roda na CPU, então não passa pela fila: roda dentro da API.
- Só a API usa a fila. Os scripts (`src/run_*.py`) rodam direto, então um script iniciado enquanto o worker executa um job disputa a GPU com ele.

`GET /queue/` mostra o job em execução, os jobs na fila em ordem e se o worker está vivo. `active` é o número de jobs que ainda faltam terminar (em execução mais na fila).

## Subindo o servidor

Três processos, a partir da raiz do repositório:

```bash
redis-server                                                     # ou: docker run -d -p 6379:6379 redis:7-alpine
poetry run python -m src.api.worker                              # executa os jobs da fila
poetry run uvicorn src.api.server:app --host 0.0.0.0 --port 8000 # recebe os jobs e os coloca na fila
```

`REDIS_URL` define o endereço do Redis (padrão `redis://localhost:6379/0`). Sem Redis, as rotas que usam a fila respondem 503. A documentação interativa fica em `http://localhost:8000/docs`. A imagem Docker e os scripts de configuração sobem os três; veja [Implantação](DEPLOYMENT.md).

As rotas terminam com barra (`/annotation/`); sem ela, o FastAPI responde com um redirecionamento.

## Rotas

| Método | Caminho | Função |
|---|---|---|
| GET | `/` | informações do serviço e lista de rotas |
| GET | `/health` | verificação de saúde |
| GET | `/datasets/` | datasets registrados, incluindo os locais |
| GET | `/queue/` | job em execução, jobs na fila e status do worker |
| POST | `/annotation/` | coloca uma anotação na fila; corpo = JSON de experimento de anotação. Com um bloco `class_filter` ativado, roda a anotação em duas fases |
| GET | `/annotation/` | lista os jobs de anotação, multiclasse e binária |
| GET | `/annotation/{id}` | status, posição na fila, progresso e resultados |
| POST | `/annotation/{id}/cancel` | cancela uma anotação, na fila ou em execução (vale também para a anotação binária) |
| DELETE | `/annotation/{id}` | remove da lista um job terminado |
| POST | `/binary-annotation/` | coloca uma anotação binária na fila (sim/não por classe); corpo = JSON de experimento binário |
| POST | `/binary-annotation/consensus` | aplica o consenso a uma execução de anotação binária; status em `/consensus/{id}` |
| POST | `/consensus/` | aplica o consenso a uma execução de anotação |
| GET | `/consensus/` | lista os jobs de consenso |
| GET | `/consensus/{id}` | status |
| DELETE | `/consensus/{id}` | remove da lista |
| POST | `/fine-tuning/` | coloca um fine-tuning na fila; corpo = JSON de experimento de fine-tuning |
| GET | `/fine-tuning/` | lista os jobs de fine-tuning |
| GET | `/fine-tuning/{id}` | status |
| POST | `/fine-tuning/{id}/cancel` | cancela um fine-tuning, na fila ou em execução |
| DELETE | `/fine-tuning/{id}` | remove da lista um job terminado |

Os jobs da fila passam por `queued`, `running` e depois `completed`, `failed` ou `cancelled`, com `cancelling` no meio quando um job em execução é cancelado. Enquanto um job espera, a `message` dele mostra a posição (`Na fila (posição 2 de 3)`) e avisa quando não há worker rodando. Os jobs de consenso começam como `pending`.

## Exemplos

```bash
# Anotação
curl -X POST http://localhost:8000/annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/annotation/final_experiments/02_books.json

# Anotação binária
curl -X POST http://localhost:8000/binary-annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/binary_annotation/exemplo_tickets.json

# Consenso
curl -X POST http://localhost:8000/consensus/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/consensus/final_experiments/02_books.json

# Fine-tuning
curl -X POST http://localhost:8000/fine-tuning/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/fine_tuning/final_experiments/02_books_regime_soft_labels.json

# Status e fila
curl http://localhost:8000/annotation/<id>
curl http://localhost:8000/queue/
```

`src/api/examples/api_examples.py` tem as mesmas chamadas com `requests`.

O corpo do consenso é:

```json
{"dataset_name": "books", "results_dir": "/app/data/results", "specific_date": "2026-09-13_07-19-54",
 "consensus_threshold": 0.8, "consensus_strategy": "majority_vote", "categories": null}
```

O corpo do consenso binário é o mesmo, sem `categories`; `specific_date` é a pasta da execução dentro de `<dataset>/binary/`.

## Cancelamento

Um job na fila sai dela na hora (`cancelled`). Um job em execução vai para `cancelling`, e o worker o interrompe em cerca de dois segundos:

- **Anotação e anotação binária:** as chamadas aos modelos param (o Ollama para de gerar; os modelos continuam carregados) e as respostas já recebidas são salvas no checkpoint. Iniciar o mesmo experimento de novo retoma a partir dele. Nas execuções em duas fases, defina `class_filter.resume_from` com o timestamp da execução.
- **Fine-tuning:** o treino roda num processo separado. O cancelamento mata esse processo e os processos dos folds, o que libera a GPU. A pasta da execução guarda o que já foi escrito, e `resume_from` pode continuá-la.
- **Consenso:** não pode ser cancelado. É curto.

## Observações

- O worker roda fora da API, então o `--reload` da API não interrompe um job em execução. Mudanças no código só chegam aos jobs depois que o worker reinicia.
- Se o worker morrer durante um job (por exemplo, quando a máquina reinicia), esse job é marcado como `failed` quando o worker sobe de novo. Envie o job outra vez; no fine-tuning, `resume_from` reaproveita os folds já terminados.
- O checkpoint da anotação é por dataset, então a fila também impede que duas anotações do mesmo dataset misturem seus checkpoints.
- O estado dos jobs de consenso fica em memória e se perde quando a API reinicia. Os resultados em disco não são afetados.
