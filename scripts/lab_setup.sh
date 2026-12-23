#!/bin/bash
# =============================================================
# scripts/lab_setup.sh — prepara e sobe o llm-annotation numa máquina do
# laboratório (Linux com GPU NVIDIA, ex.: RTX 6000 Ada 48 GB), sem Docker
#
# Mesmo fluxo do scripts/runpod_setup.sh, adaptado para a máquina física:
#   - funciona SEM root: pyenv, Poetry e Ollama ficam em $BASE_DIR (sudo só
#     é usado, se disponível, para os pacotes do sistema)
#   - Ollama extraído em $BASE_DIR/ollama, sem serviço systemd; se já houver
#     um Ollama do sistema na porta 11434 (a que a aplicação usa), o script
#     para com instruções em vez de criar conflito
#   - VRAM de 48 GB: OLLAMA_NUM_PARALLEL=15 (= max_concurrent_classes da
#     anotação binária) com contexto 6000 (modelos sem reasoning; maior
#     prompt dos cenários ~2700 tokens); ver o passo 7 se não couber
#   - Redis do sistema (apt, com sudo) ou compilado em $BASE_DIR/redis (sem root)
#
# Processos (tmux): ollama, redis (fila e status dos jobs), worker (executa
# os jobs da fila, um por vez) e api (só enfileira e consulta)
#
# Idempotente: refaz todos os passos; o que já existe é conferido e mantido.
#
# Uso:
#   bash lab_setup.sh                        # modo anotação (padrão)
#   MODO=finetuning bash lab_setup.sh        # API sem o Ollama na GPU
#   Opcionais: BASE_DIR=~/llm  BRANCH=main  GPU=0  API_PORT=8001  OLLAMA_VERSION=0.17.1
#              OLLAMA_CONTEXT_LENGTH=6000  OLLAMA_NUM_PARALLEL=15  OLLAMA_NUM_THREAD=<n>
# =============================================================
set -e

BASE_DIR="${BASE_DIR:-$HOME/llm}"
REPO_DIR="$BASE_DIR/llm-annotation"
REPO_URL=https://github.com/Ktzani/llm-annotation.git
BRANCH="${BRANCH:-main}"
PYTHON_VERSION=3.11.9
POETRY_VERSION=2.2.1
MODELS=(qwen3:8b mistral:7b deepseek-r1:8b)
NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-15}"
CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-6000}"
MODO="${MODO:-anotacao}"
GPU="${GPU:-0}"
API_PORT="${API_PORT:-8001}"
# Versão fixa: no 0.40.x o think=false não desliga o raciocínio do deepseek-r1 (no 0.17.1 desliga: 8 tokens)
OLLAMA_VERSION="${OLLAMA_VERSION:-0.17.1}"
OLLAMA_DIR="$BASE_DIR/ollama"
OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"
REDIS_HOME="$BASE_DIR/redis"

step() { echo; echo "===== $* ====="; }
warn() { echo "AVISO: $*" >&2; }
die()  { echo "ERRO: $*" >&2; exit 1; }

# Cota de CPU (cgroup, se houver) ou núcleos da máquina
available_cpus() {
    local quota="" period=""
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
        quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    fi
    if [ -n "$quota" ] && [ "$quota" != "max" ] && [ "$quota" -gt 0 ]; then
        echo $(( quota / period ))
    else
        nproc
    fi
}
CPUS=$(available_cpus)

# -------------------------------------------------------------
step "0. Verificações: GPU e permissões"
command -v nvidia-smi > /dev/null || die "nvidia-smi não encontrado: driver NVIDIA ausente"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
if [ "$(id -u)" -eq 0 ]; then SUDO=""; HAS_ROOT=1
elif sudo -n true 2> /dev/null; then SUDO="sudo"; HAS_ROOT=1
else SUDO=""; HAS_ROOT=0; fi
echo "root/sudo: $([ $HAS_ROOT -eq 1 ] && echo sim || echo 'não (instalação só no usuário)') | CPUs: $CPUS | base: $BASE_DIR"

# -------------------------------------------------------------
step "1. Pacotes do sistema"
if [ $HAS_ROOT -eq 1 ]; then
    $SUDO apt-get update
    DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y \
        build-essential libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
        libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev \
        curl git tmux pciutils zstd pipx redis-server
else
    missing=""
    for cmd in git curl tmux zstd gcc make; do command -v $cmd > /dev/null || missing="$missing $cmd"; done
    [ -z "$missing" ] || die "faltam no sistema:$missing — peça ao administrador (apt-get install$missing) ou rode com sudo"
    warn "sem sudo: as bibliotecas de compilação do Python (libssl-dev, libffi-dev, ...) não podem ser conferidas; se o 'pyenv install' falhar, peça para instalá-las"
fi

# -------------------------------------------------------------
step "2. Pasta base $BASE_DIR (precisa aceitar chmod e symlink)"
mkdir -p "$BASE_DIR"
cd "$BASE_DIR"
if touch .t && chmod +x .t && ln -sf .t .l; then
    echo "pasta OK"; rm -f .t .l
else
    rm -f .t .l; die "$BASE_DIR não aceita chmod/symlink (disco de rede?) — use BASE_DIR em disco local"
fi

# -------------------------------------------------------------
step "3. env.sh + ~/.bashrc"
cat > "$BASE_DIR/env.sh" << EOF
# Gerado por scripts/lab_setup.sh
export PYENV_ROOT=$BASE_DIR/.pyenv
export PATH="\$PYENV_ROOT/bin:$OLLAMA_DIR/bin:$REDIS_HOME/bin:\$HOME/.local/bin:\$PATH"
command -v pyenv > /dev/null && eval "\$(pyenv init - bash)"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$REPO_DIR/data/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=1
# Ollama: NUM_PARALLEL >= max_concurrent_classes (binária) / max_concurrent_texts
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_NUM_PARALLEL=$NUM_PARALLEL
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=$CONTEXT_LENGTH
export OLLAMA_KEEP_ALIVE=24h
export OLLAMA_MAX_LOADED_MODELS=3
export OLLAMA_MODELS=$BASE_DIR/ollama-models
# Coluna run_env do checkpoint de anotação
export ANNOTATION_RUN_ENV=lab
EOF
grep -q "source $BASE_DIR/env.sh" ~/.bashrc 2> /dev/null || echo "source $BASE_DIR/env.sh" >> ~/.bashrc

# -------------------------------------------------------------
step "4. pyenv + Python $PYTHON_VERSION"
[ -d "$BASE_DIR/.pyenv" ] || git clone https://github.com/pyenv/pyenv.git "$BASE_DIR/.pyenv"
source "$BASE_DIR/env.sh"
pyenv install -s "$PYTHON_VERSION"

# -------------------------------------------------------------
step "5. Repositório (branch $BRANCH), .python-version, .env"
if [ ! -e "$REPO_DIR" ]; then
    git clone -b "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
git status -sb | head -3
[ "$(git branch --show-current)" = "$BRANCH" ] \
    || warn "o repositório está na branch '$(git branch --show-current)', não em '$BRANCH' (não troquei para não mexer no seu trabalho)"
[ -f src/api/routes/binary_annotation.py ] \
    || warn "src/api/routes/binary_annotation.py não existe: a anotação binária ainda não está nesta branch (commit/push pendente?)"

pyenv local "$PYTHON_VERSION"
if [ ! -f .env ]; then
    cp .env-example .env
    warn ".env criado a partir do .env-example — preencha os tokens"
fi
mkdir -p data/results data/.cache data/datasets

# -------------------------------------------------------------
step "6. Poetry $POETRY_VERSION + .venv no repositório"
if ! command -v poetry > /dev/null; then
    curl -sSL https://install.python-poetry.org | python3 - --version "$POETRY_VERSION" \
        || pipx install "poetry==$POETRY_VERSION"
fi
poetry config virtualenvs.in-project true --local
.venv/bin/python --version > /dev/null 2>&1 || rm -rf .venv
poetry env use "$(pyenv which python)"
poetry install
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())" || true

# -------------------------------------------------------------
step "7. Ollama (em $OLLAMA_DIR, sem serviço do sistema) + modelos"
# A aplicação chama http://localhost:11434: a porta precisa ser deste Ollama
if ! tmux has-session -t ollama 2> /dev/null && curl -sf localhost:11434/api/tags > /dev/null; then
    if systemctl is-active --quiet ollama 2> /dev/null; then
        [ $HAS_ROOT -eq 1 ] || die "há um Ollama do sistema (systemd) na porta 11434 com outra configuração — peça para pararem: sudo systemctl disable --now ollama"
        warn "parando o Ollama do sistema (systemd) para usar a configuração deste script"
        $SUDO systemctl disable --now ollama
    else
        die "a porta 11434 já está em uso por outro processo: $(command -v ss > /dev/null && ss -ltnp 2> /dev/null | grep 11434)"
    fi
fi

# Marcador gravado só ao fim de uma extração completa: instalação pela metade ou de outra versão é refeita
if [ ! -f "$OLLAMA_DIR/.instalado-$OLLAMA_VERSION" ]; then
    tmux kill-session -t ollama 2> /dev/null || true
    rm -rf "$OLLAMA_DIR" && mkdir -p "$OLLAMA_DIR"
    # Baixa inteiro e confere antes de extrair: um download interrompido no pipe deixava a instalação pela metade
    curl -fL --progress-bar "https://ollama.com/download/ollama-linux-amd64.tar.zst?version=$OLLAMA_VERSION" -o /tmp/ollama.$$.tar.zst
    zstd -tq /tmp/ollama.$$.tar.zst || die "download do Ollama corrompido — rode o script de novo"
    zstd -dc /tmp/ollama.$$.tar.zst | tar -xf - -C "$OLLAMA_DIR"
    rm -f /tmp/ollama.$$.tar.zst
    touch "$OLLAMA_DIR/.instalado-$OLLAMA_VERSION"
fi
"$OLLAMA_BIN" --version

tmux kill-session -t ollama 2> /dev/null || true
tmux new-session -d -s ollama "source $BASE_DIR/env.sh; CUDA_VISIBLE_DEVICES=$GPU $OLLAMA_BIN serve; exec bash"
for _ in $(seq 1 60); do curl -sf localhost:11434/api/tags > /dev/null && break; sleep 1; done
curl -sf localhost:11434/api/tags > /dev/null || die "o Ollama não subiu — veja: tmux attach -t ollama"

# Limita as threads de CPU de cada llama-server (sem isso, cada um usa todos os núcleos)
NUM_THREAD="${OLLAMA_NUM_THREAD:-$(( (CPUS - 2) / ${#MODELS[@]} ))}"
[ "$NUM_THREAD" -lt 1 ] && NUM_THREAD=1
echo "num_thread=$NUM_THREAD por modelo ($CPUS CPUs / ${#MODELS[@]} modelos)"
for m in "${MODELS[@]}"; do
    "$OLLAMA_BIN" show "$m" > /dev/null 2>&1 || "$OLLAMA_BIN" pull "$m"
    "$OLLAMA_BIN" show "$m" --modelfile | grep -v '^PARAMETER num_thread' > /tmp/Modelfile.$$
    echo "PARAMETER num_thread $NUM_THREAD" >> /tmp/Modelfile.$$
    "$OLLAMA_BIN" create "$m" -f /tmp/Modelfile.$$ > /dev/null
done
rm -f /tmp/Modelfile.$$

if [ "$MODO" = "finetuning" ]; then
    echo "MODO=finetuning → Ollama derrubado (GPU livre para os folds)"
    tmux kill-session -t ollama 2> /dev/null || true
else
    for m in "${MODELS[@]}"; do
        curl -s localhost:11434/api/generate -d "{\"model\":\"$m\"}" > /dev/null
    done
    "$OLLAMA_BIN" ps
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    # Modelo que não coube na VRAM roda parte na CPU (lento): reduza o contexto
    if "$OLLAMA_BIN" ps | tail -n +2 | grep -qv "100% GPU"; then
        warn "algum modelo não está 100% na GPU (VRAM insuficiente). Rode de novo com OLLAMA_CONTEXT_LENGTH=8192"
    fi
fi

# -------------------------------------------------------------
step "8. Redis (fila e status dos jobs, em $BASE_DIR/redis-data)"
if ! command -v redis-server > /dev/null; then
    # Sem sudo: compila em $REDIS_HOME (só precisa de gcc e make)
    rm -rf /tmp/redis.$$ && mkdir -p /tmp/redis.$$
    curl -fsSL https://download.redis.io/redis-stable.tar.gz | tar -xz -C /tmp/redis.$$ --strip-components=1
    make -C /tmp/redis.$$ -j"$CPUS" > /dev/null
    make -C /tmp/redis.$$ PREFIX="$REDIS_HOME" install > /dev/null
    rm -rf /tmp/redis.$$
fi
redis-server --version
if ! tmux has-session -t redis 2> /dev/null && redis-cli ping > /dev/null 2>&1; then
    warn "já há um Redis na porta 6379 que não foi subido por este script: a API e o worker vão usá-lo"
fi
mkdir -p "$BASE_DIR/redis-data"
tmux kill-session -t redis 2> /dev/null || true
tmux new-session -d -s redis "source $BASE_DIR/env.sh; redis-server --dir $BASE_DIR/redis-data --appendonly yes --bind 127.0.0.1; exec bash"
for _ in $(seq 1 30); do redis-cli ping > /dev/null 2>&1 && break; sleep 1; done
redis-cli ping || die "o Redis não subiu — veja: tmux attach -t redis"

# -------------------------------------------------------------
step "9. Worker da fila (tmux 'worker') e API (tmux 'api')"
OMP_THREADS=$(( CPUS / 5 ))
[ "$OMP_THREADS" -lt 1 ] && OMP_THREADS=1
RUN_ENV="cd $REPO_DIR && source $BASE_DIR/env.sh && OMP_NUM_THREADS=$OMP_THREADS TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$GPU"

# O worker executa os jobs, um por vez, separado da API: o --reload dela não interrompe a anotação
tmux kill-session -t worker 2> /dev/null || true
tmux new-session -d -s worker "$RUN_ENV .venv/bin/python -m src.api.worker; exec bash"

tmux kill-session -t api 2> /dev/null || true
tmux new-session -d -s api "$RUN_ENV .venv/bin/python -m uvicorn src.api.server:app --host 0.0.0.0 --port $API_PORT --reload --reload-dir src; exec bash"
for _ in $(seq 1 120); do curl -sf localhost:$API_PORT/health > /dev/null && break; sleep 1; done
curl -s localhost:$API_PORT/health; echo
curl -s localhost:$API_PORT/queue/; echo

# -------------------------------------------------------------
step "Pronto"
echo "Logs:   tmux attach -t worker (jobs)  |  api  |  ollama  |  redis   (sair: Ctrl+B depois D)"
echo "Fila:   curl -s localhost:$API_PORT/queue/"
