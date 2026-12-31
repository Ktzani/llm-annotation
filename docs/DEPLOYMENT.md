# Implantação

Há quatro formas de rodar o trabalho de GPU: uma imagem Docker numa máquina com GPUs NVIDIA, uma configuração nativa para pods de GPU que não rodam Docker, uma configuração nativa para máquinas Linux com GPU sem root, ou uma instalação local simples (veja [Primeiros passos](GETTING_STARTED.md)). Todas rodam a API com a fila de jobs no Redis e o worker (veja [API REST](API.md#fila-de-jobs)). O app de validação humana é implantado à parte; veja [Validação humana](HUMAN_VALIDATION.md#implantação).

## Conteúdo

- [Docker em uma máquina com GPU](#docker-em-uma-máquina-com-gpu)
- [Pods de GPU sem Docker](#pods-de-gpu-sem-docker)
- [Máquinas Linux com GPU sem root](#máquinas-linux-com-gpu-sem-root)
- [Configurações do servidor Ollama](#configurações-do-servidor-ollama)
- [Versão do Ollama](#versão-do-ollama)
- [Transferindo dados de e para um servidor](#transferindo-dados-de-e-para-um-servidor)
- [Recursos computacionais usados no artigo](#recursos-computacionais-usados-no-artigo)

## Docker em uma máquina com GPU

`docker/Dockerfile` gera uma imagem com CUDA 12.1, Python 3.11, as dependências do projeto e o Ollama. `docker/docker-compose.yml` executa essa imagem com uma ou mais GPUs, ao lado de um serviço `redis` que guarda a fila de jobs. O entrypoint do contêiner inicia o worker (e o reinicia se ele sair) e depois a API.

```bash
docker build -f docker/Dockerfile -t llm-annotation:latest .

# Anotação: sobe o Ollama, baixa e pré-carrega os três modelos, depois a API
ENABLE_ANNOTATION=1 GPU_IDS=0 PORT=8000 OLLAMA_PORT=11434 \
  docker compose -p gpu0 -f docker/docker-compose.yml up -d

# Só fine-tuning: API sem Ollama, deixando a GPU livre
ENABLE_ANNOTATION=0 GPU_IDS=0 PORT=8000 \
  docker compose -p gpu0 -f docker/docker-compose.yml up -d
```

| Variável | Padrão | Significado |
|---|---|---|
| `GPU_IDS` | `0` | GPUs entregues ao contêiner (`0`, `0,1`, `all`) |
| `CUDA_DEVICE_IDS` | `0` | `CUDA_VISIBLE_DEVICES` dentro do contêiner |
| `PORT` | 8000 | porta da API no host |
| `OLLAMA_PORT` | 11434 | porta do Ollama no host |
| `ENABLE_ANNOTATION` | 0 | 1 sobe o Ollama, baixa e pré-carrega os modelos |
| `OLLAMA_ANNOTATION_MODELS` | `qwen3:8b llama3.1:8b deepseek-r1:8b` | modelos a baixar e pré-carregar |
| `OLLAMA_NUM_THREAD` | calculado a partir da cota de CPU do contêiner | threads de CPU por modelo; 0 desativa o limite |
| `OLLAMA_LOG` | `/dev/null` | arquivo de log do Ollama |
| `OLLAMA_*` | veja abaixo | configurações do servidor |

Para rodar um contêiner por GPU, use um `-p <project>` e uma `PORT` diferentes em cada um. Cada projeto ganha o próprio Redis, então cada GPU tem a própria fila.

- `data/` é montado em `/app/data`. O diretório de trabalho é `/app`, então os caminhos `data/results` e `data/.cache` dos arquivos de experimento apontam para a pasta montada.
- `src/` também é montado, então as mudanças no código valem sem refazer o build. A API roda com `--reload` e reinicia a cada mudança; o worker não, então um job em execução não é interrompido, e as mudanças no código dos jobs valem quando o contêiner reinicia.
- Os modelos do Ollama ficam no volume nomeado `ollama_models`; a fila e o histórico de jobs, em `<project>_redis_data`.
- Com uma fila mista (anotação e fine-tuning), suba com `ENABLE_ANNOTATION=1`: o worker descarrega os modelos do Ollama antes de cada fine-tuning.
- Refaça o build da imagem depois de atualizar a partir de uma versão sem a fila, já que o pacote `redis` é uma dependência nova.

Comandos úteis:

```bash
docker compose -p gpu0 -f docker/docker-compose.yml logs -f      # API e worker
curl -s localhost:8000/queue/                                      # jobs em execução e na fila
docker compose -p gpu0 -f docker/docker-compose.yml down
docker compose -p gpu0 -f docker/docker-compose.yml run --rm llm-annotation pytest   # o entrypoint repassa bash, sh e pytest
```

## Pods de GPU sem Docker

Alguns pods de GPU na nuvem são contêineres sem privilégios, onde o Docker não roda. `scripts/runpod_setup.sh` instala tudo nativamente e é idempotente, então pode rodar num pod novo ou reiniciado:

- pyenv com Python 3.11.9;
- Poetry;
- Ollama 0.17.1;
- os três modelos, com um limite de threads de CPU por modelo;
- Redis.

Depois ele sobe o Ollama, o Redis, o worker e a API em sessões `tmux` (`ollama`, `redis`, `worker`, `api`). Os arquivos persistentes ficam em `/workspace`; o Redis guarda a fila em `/workspace/redis/<pod id>`, uma pasta por pod.

```bash
bash /workspace/runpod_setup.sh                    # anotação (padrão)
MODO=finetuning bash /workspace/runpod_setup.sh    # API sem Ollama na GPU
GPU=0 OLLAMA_NUM_THREAD=8 bash /workspace/runpod_setup.sh
```

Edite `REPO_URL` no início do script para apontar para a sua cópia do repositório. Exponha a porta 8000 no painel do provedor. O script define `ANNOTATION_RUN_ENV=runpod`, que é gravado na coluna `run_env` das anotações. Em pods com cota de CPU limitada (throttling), limitar as threads por modelo (`OLLAMA_NUM_THREAD`) evita que o Ollama trave.

`scripts/runpod_auto_stop.sh` para o pod (stop, não terminate) assim que a fila esvazia, então dá para deixar um pod executando um lote de jobs na fila. Ele consulta `GET /queue/` a cada cinco minutos e nunca para o pod enquanto a API ou o Redis estiverem inacessíveis:

```bash
tmux new-session -d -s watch "bash /workspace/llm-annotation/scripts/runpod_auto_stop.sh"
```

## Máquinas Linux com GPU sem root

`scripts/lab_setup.sh` segue os mesmos passos numa máquina Linux física com GPU NVIDIA em que o usuário pode não ter root. Tudo fica em `BASE_DIR` (padrão `~/llm`): pyenv, Poetry, Ollama 0.17.1 e seus modelos, e Redis. Com `sudo`, o Redis e as bibliotecas de compilação vêm do apt; sem ele, o Redis é compilado a partir do código-fonte, o que exige só `gcc` e `make`. Os processos rodam nas mesmas quatro sessões `tmux`, e a API escuta em `API_PORT` (padrão 8001).

```bash
bash lab_setup.sh                                  # anotação (padrão)
MODO=finetuning bash lab_setup.sh                  # API sem Ollama na GPU
BASE_DIR=~/llm BRANCH=main GPU=0 API_PORT=8001 bash lab_setup.sh
```

Os padrões do script visam a anotação binária numa GPU de 48 GB: a lista de modelos no início do script, `OLLAMA_NUM_PARALLEL=15` e um contexto de 6.000 tokens. Se um Ollama do sistema já ocupar a porta 11434, o script para com instruções em vez de subir um segundo.

## Configurações do servidor Ollama

As execuções do artigo usaram estas configurações do servidor (os padrões do `docker-compose.yml` e da configuração dos pods):

```bash
OLLAMA_NUM_PARALLEL=15 \
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_CONTEXT_LENGTH=12288 \
OLLAMA_KEEP_ALIVE=24h \
ollama serve
```

- `OLLAMA_NUM_PARALLEL` precisa ser pelo menos o `max_concurrent_texts` do experimento, porque cada texto manda uma requisição para cada modelo ao mesmo tempo.
- O contexto de 12.288 tokens deixa espaço para os traços de raciocínio.
- O KV cache de 8 bits (`q8_0`) e o flash attention reduzem o uso de memória, então os três modelos de 8B cabem numa GPU de 80 GB.

O pré-carregamento evita que o primeiro carregamento entre na medição de tempo:

```bash
curl http://localhost:11434/api/generate -d '{"model": "qwen3:8b"}'
curl http://localhost:11434/api/generate -d '{"model": "llama3.1:8b"}'
curl http://localhost:11434/api/generate -d '{"model": "deepseek-r1:8b"}'
```

## Versão do Ollama

Fixe o Ollama na versão **0.17.1** para reproduzir o artigo. Versões posteriores mudaram o tratamento da saída de raciocínio ("thinking") do DeepSeek-R1, o que muda o que o parser recebe. O script dos pods fixa essa versão; o Dockerfile instala a mais recente, então fixe a versão lá também se refizer o build da imagem.

## Transferindo dados de e para um servidor

Os resultados ficam em `data/results/<dataset>/<date>/`. Copie pastas de execução inteiras, por exemplo:

```bash
scp -r data/results/books <host>:<path>/llm-annotation/data/results/
scp -r <host>:<path>/llm-annotation/data/results/books/<date>/finetuning ./data/results/books/<date>/
```

O fine-tuning apaga os pesos dos checkpoints no final e mantém os pesos finais de cada fold em `final_model/` (cerca de 0,5 GB por fold no RoBERTa-base). Uma config de fine-tuning com `export_dir` também grava uma cópia de cada execução concluída sem os pesos, pequena o bastante para ser transferida.

Nos pods configurados com `scripts/runpod_setup.sh`, essa cópia também é enviada com o rclone para `RESULTS_REMOTE` (padrão `gdrive:llm-annotation/results_corrected`); com o Google Drive para computador, ela depois sincroniza com a sua máquina. A config do rclone fica no volume, então todos os pods que o compartilham usam a mesma. Configure uma vez, a partir de qualquer pod. Falhas de envio só vão para o log, e os arquivos continuam no volume.

```bash
rclone config    # novo remote "gdrive", tipo drive, escopo drive.file, sem navegador: rode no seu computador o comando `rclone authorize` que ele imprime
rclone mkdir gdrive:llm-annotation/results_corrected/<dataset>/<date>/finetuning    # uma vez por dataset, antes de os pods em paralelo enviarem
```

`src/utils/clean_checkpoints.py` remove pesos que sobraram de execuções antigas.

## Recursos computacionais usados no artigo

Todo o trabalho de GPU rodou em GPUs NVIDIA A100 de 80 GB.

- **Anotação:** os três modelos foram servidos juntos por uma instância do Ollama numa GPU, com 15 documentos simultâneos por modelo. Cada texto foi anotado uma vez por modelo.
- **Fine-tuning:** cinco folds foram treinados em paralelo numa GPU. Uma execução de dez folds levou cerca de 16 horas no Books e 18 horas no DBLP. As 22 execuções dos cinco alvos derivados só dos votos somaram cerca de 400 horas de GPU. As seis execuções do Restricted (60 treinos, em três GPUs) somaram cerca de 104 a mais.
