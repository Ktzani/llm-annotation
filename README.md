# LLM Annotation

Um framework para rotular textos com várias LLMs abertas, estudar onde elas discordam, auditar os votos com avaliadores humanos e treinar classificadores com o resultado.

É o código por trás de um artigo sobre o que o voto majoritário descarta. Três LLMs votam em cada documento. Quando duas concordam e uma diverge, o framework guarda o voto divergente, pergunta aos avaliadores se ele recupera um rótulo que a maioria deixou passar e testa se um modelo estudante treinado com as proporções de votos aprende qual alternativa combina com qual texto.

## O que faz

```mermaid
flowchart LR
    data["Dataset<br/>HF Hub ou local"] --> ann["Anotação com LLMs<br/>Ollama, HF, Groq<br/>N votos por texto"]
    ann --> cons["Consenso<br/>maioria, padrões de voto,<br/>concordância"]
    cons --> ft["Fine-tuning<br/>RoBERTa com maioria,<br/>votos ou controles"]
    ft --> an["Análises<br/>testes pareados, top-k,<br/>AUROC de pareamento, calibração"]
    cons --> hv["Validação humana<br/>às cegas, app web em rodadas"]
```

- **Anotação:** qualquer número de LLMs rotula cada texto em zero-shot ou few-shot, via Ollama, pesos locais do Hugging Face, Hugging Face Inference API ou Groq. As respostas são convertidas em índices de classe, e as respostas inválidas ficam como `-1`. As execuções salvam checkpoints e podem ser retomadas.
- **Consenso:** voto majoritário e outras estratégias de resolução, padrões de voto (unânime, dividido, todos diferentes, inválido), concordância par a par, κ de Cohen e de Fleiss.
- **Anotação em duas fases:** um classificador leve reduz a lista de classes aos top-k candidatos antes de as LLMs responderem.
- **Anotação binária:** para tarefas com muitas classes ou multirrótulo, cada modelo responde sim ou não para cada classe, com um prompt por classe.
- **Fine-tuning:** treino com validação cruzada de um classificador do Hugging Face sobre:
  - o rótulo majoritário;
  - a distribuição de votos;
  - alvos de controle (label smoothing, minoritário aleatório, minoritário permutado).

  Os conjuntos de teste usam os rótulos do benchmark, e os textos que vazam do treino são removidos.
- **Avaliação:** comparações pareadas por fold com a correção de Nadeau–Bengio, consolidação das sementes (seeds), AUROC de pareamento dentro do bloco, desfechos top-k e calibração por estrato de concordância.
- **Validação humana:** um app web para auditorias às cegas em rodadas. Ele cuida da amostragem incremental estratificada, dos julgamentos em duas etapas, das regras ordenadas de desfecho, de um estimador estratificado com regra de parada baseada em precisão e das notificações por e-mail.
- **API REST:** anotação, anotação binária, consenso e fine-tuning como jobs, com os mesmos arquivos JSON usados pelos scripts. Os jobs de anotação e de fine-tuning dividem uma única fila no Redis, e um worker separado os executa um de cada vez, nunca em paralelo.

## Início rápido

```bash
git clone <repository-url>
cd llm-annotation
poetry install

ollama serve &
ollama pull qwen3:8b && ollama pull llama3.1:8b && ollama pull deepseek-r1:8b

# Anote o dataset de exemplo incluído: defina run_type = "dataset" e
# experiment = "general_dataset/basico" em src/run_annotation.py e depois rode:
poetry run python -m src.run_annotation
```

Veja [Primeiros passos](docs/GETTING_STARTED.md) para o passo a passo completo.

Os pontos de entrada são scripts em `src/` configurados por variáveis no início de `main()`, rodados a partir da raiz do repositório:

| Script | Executa |
|---|---|
| `src/run_annotation.py` | anotação com LLMs (`mode = "multiclass"` ou `"binary"`) |
| `src/run_consensus.py` | consenso sobre uma execução de anotação (multiclasse ou binária) |
| `src/run_two_phase_annotation.py` | anotação em duas fases |
| `src/run_fine_tunning.py` | fine-tuning |
| `src/run_instance_selection.py` | seleção de instâncias com BiO-IS |
| `src/run_perspectivism.py` | dataset com uma linha por voto |
| `src/run_human_validation.py` | app de validação humana e rodadas legadas com planilhas |

Rode qualquer um deles com `poetry run python -m src.<script>`. Os mesmos pipelines estão disponíveis pela [API REST](docs/API.md).

## Documentação

| Guia | Conteúdo |
|---|---|
| [Primeiros passos](docs/GETTING_STARTED.md) | instalação, ambiente, primeira anotação |
| [Datasets](docs/DATASETS.md) | datasets do Hugging Face e locais, folds, identidade dos textos |
| [Anotação](docs/ANNOTATION.md) | modelos, prompts, arquivos de experimento, respostas inválidas, consenso, anotação em duas fases e binária, BiO-IS |
| [Fine-tuning](docs/FINE_TUNING.md) | alvos de treino, pipeline, saídas, módulos de avaliação, estatística |
| [Validação humana](docs/HUMAN_VALIDATION.md) | protocolo de auditoria, app web, implantação, saídas |
| [API REST](docs/API.md) | fila de jobs, worker, rotas, exemplos, cancelamento |
| [Implantação](docs/DEPLOYMENT.md) | Docker em máquinas com GPU, pods de GPU e máquinas sem root, configurações do Ollama, recursos computacionais |
| [Reproduzindo o artigo](docs/REPRODUCING_THE_PAPER.md) | arquivos de experimento e passos por trás de cada resultado |

## Estrutura do repositório

```
.
├── src/
│   ├── run_*.py                       # pontos de entrada
│   ├── config/                        # configurações: modelos, prompts, datasets
│   ├── systems/
│   │   ├── llm_annotation_system/     # anotação, consenso, distribuição de votos
│   │   ├── class_filter_system/       # anotação em duas fases
│   │   ├── instance_selection_system/ # BiO-IS
│   │   ├── fine_tune_system/          # treino, calibração, avaliação e comparação
│   │   └── human_validation_system/   # amostragem, estimação, saídas e o app web
│   ├── api/                           # servidor FastAPI, fila de jobs e worker
│   │   └── experiments/               # arquivos JSON dos experimentos
│   ├── notebooks/                     # notebooks de análise (mq/: resultados)
│   └── utils/                         # carga de dados, text ids, datasets locais
├── scripts/                           # análises avulsas e preparo de máquinas de GPU
├── tests/                             # validação humana, fila de jobs, anotação binária
├── docker/                            # imagens de GPU e da validação humana, compose
├── data/                              # datasets, cache, resultados (maioria fora do git)
└── docs/                              # documentação
```

## Requisitos

- Python 3.11–3.14 e Poetry 2.x.
- Ollama para as LLMs locais; o artigo usou a versão 0.17.1.
- Redis para a fila de jobs da API REST (os scripts não precisam dele).
- Uma GPU NVIDIA com CUDA para o fine-tuning.

## Dados e modelos

Os datasets vêm de um benchmark público de classificação de textos no Hugging Face Hub (`waashk/*`), cujos dataset cards declaram a licença MIT. As LLMs mantêm as próprias licenças:
- Qwen3: Apache 2.0;
- DeepSeek-R1-0528-Qwen3-8B: MIT;
- Llama 3.1: Llama 3.1 Community License.

O RoBERTa-base tem licença MIT.
