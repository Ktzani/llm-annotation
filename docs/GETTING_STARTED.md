# Primeiros passos

Este guia instala o projeto, sobe um servidor local de LLMs e roda uma primeira anotação no pequeno dataset de exemplo do repositório.

## Requisitos

- Python 3.11 a 3.14 e [Poetry](https://python-poetry.org/) 2.x.
- [Ollama](https://ollama.com/download) para as LLMs locais. As execuções do artigo usaram o Ollama 0.17.1; veja [Implantação](DEPLOYMENT.md#versão-do-ollama).
- Uma GPU NVIDIA para o fine-tuning (a validação cruzada se recusa a rodar sem CUDA) e, na prática, para anotar datasets completos. O artigo usou uma A100 de 80 GB.
- Redis, só para a fila de jobs da API REST (um `redis-server` local ou `docker run -d -p 6379:6379 redis:7-alpine`).
- Docker (opcional), para a imagem com GPU e o app de validação humana.

## Instalação

```bash
git clone <repository-url>
cd llm-annotation
poetry install
```

O PyTorch é instalado a partir do índice de wheels do CUDA 12.1 declarado no `pyproject.toml`.

Rode todos os comandos a partir da raiz do repositório: os pontos de entrada importam `src.…` e usam caminhos relativos como `src/api/experiments/` e `data/results/`.

## Ambiente

Copie `.env-example` para `.env` e preencha só o que for usar:

| Variável | Quando |
|---|---|
| `HUGGINGFACEHUB_API_TOKEN` / `HF_TOKEN` | pesos do Hugging Face com acesso restrito (provedor `transformers`) ou a Inference API |
| `GROQ_API_KEY` | provedor `groq` |
| `LOCAL_DATASETS_DIR` | datasets locais fora de `data/datasets/` |
| `ANNOTATION_RUN_ENV` | rótulo gravado na coluna `run_env` das anotações (padrão `vm`) |
| `HV_*` | app de validação humana; veja [Validação humana](HUMAN_VALIDATION.md#ambiente) |

O `.env` é ignorado pelo git. Nunca faça commit de chaves reais nem de códigos de acesso.

## Inicie o Ollama e baixe os modelos

```bash
ollama serve
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull deepseek-r1:8b
```

O lado Python sempre se conecta a `http://localhost:11434` (`PROVIDER_CONFIGS` em `src/config/llms.py`). As configurações do servidor usadas no artigo estão em [Implantação](DEPLOYMENT.md#configurações-do-servidor-ollama).

## Primeira anotação

O repositório traz um pequeno dataset local, `data/datasets/exemplo_tickets/`: 30 tickets de suporte em três classes. Os experimentos prontos para ele estão em `src/api/experiments/annotation/general_dataset/`.

1. Abra `src/run_annotation.py` e defina:
   ```python
   run_type = "dataset"
   experiment = "general_dataset/basico"
   ```
2. Os JSONs de exemplo já gravam em `data/results` e fazem cache em `data/.cache`. Nos seus próprios arquivos de experimento, sempre defina `results.dir` e `cache.dir`, porque os padrões do schema dependem da máquina.
3. Rode:
   ```bash
   poetry run python -m src.run_annotation
   ```

A execução grava `data/results/exemplo_tickets/<timestamp>/annotations.csv`, com um voto por modelo e texto, e também `model_metrics.csv` quando o dataset tem rótulos.

`run_type = "single_text"` anota só o primeiro texto com o primeiro modelo e não grava nada. Serve para conferir o prompt e a conexão.

## Consenso

Abra `src/run_consensus.py`, defina `dataset_name = "exemplo_tickets"`, adicione `results_dir="data/results"` na chamada a `ConsensusConfig(...)` e rode:

```bash
poetry run python -m src.run_consensus
```

Isso grava `consensus/` e `summary/` dentro da pasta da execução. Veja [Anotação](ANNOTATION.md#consenso).

## Usando a API

Todo pipeline também pode rodar como um job pela API REST. A API coloca os jobs de anotação e de fine-tuning em uma única fila no Redis, e um worker separado executa um de cada vez, nunca em paralelo. Por isso, suba os três:

```bash
redis-server &
poetry run python -m src.api.worker &
poetry run uvicorn src.api.server:app --host 0.0.0.0 --port 8000

curl -X POST http://localhost:8000/annotation/ \
     -H "Content-Type: application/json" \
     -d @src/api/experiments/annotation/general_dataset/basico.json
curl http://localhost:8000/queue/
```

O corpo da requisição é o mesmo JSON do arquivo de experimento. Veja [API](API.md).

## Próximos passos

- [Datasets](DATASETS.md): use o Hugging Face ou os seus próprios dados.
- [Anotação](ANNOTATION.md): modelos, prompts, arquivos de experimento, consenso, anotação em duas fases e anotação binária.
- [Fine-tuning](FINE_TUNING.md): treine o RoBERTa com os rótulos das LLMs ou com as distribuições de votos.
- [Reproduzindo o artigo](REPRODUCING_THE_PAPER.md).
