"""
Human Validation Configurations - Incremental sampling and human validation materials
"""

# =============================================================================
# SAMPLING
# =============================================================================

HUMAN_VALIDATION_SEED = 42

# Documents per agreement group in round 1 and in each following round
INITIAL_ROUND_SIZE = 30
INCREMENT_SIZE = 10

# When a group stops, its slots go to the active ones: the round load stays at
# INCREMENT_SIZE x 3 groups (3 active: 10 each; 2 active: 15 each; 1 active: 30)
REDISTRIBUTE_STOPPED_QUOTA = True

# Minimum per class in round 1 (the stratified variance estimator requires n_h >= 2)
MIN_PER_CLASS_FIRST_ROUND = 2

# =============================================================================
# ESTIMATION (stopping criterion)
# =============================================================================

# Minimum n per group before checking for stopping (CLT rule, Merlo et al., CIKM'25)
MIN_SAMPLE_FOR_STOPPING = 30

# Stops when the MoE of the Wald CI of the primary metric is <= MOE_THRESHOLD
MOE_THRESHOLD = 0.05
CONFIDENCE_LEVEL = 0.95
PRIMARY_METRIC = "acerto_referencia"
# Fleiss' κ also per block of rounds: 1..(KAPPA_SPLIT_ROUND - 1) and KAPPA_SPLIT_ROUND onward
KAPPA_SPLIT_ROUND = 5

# Pseudo-count in the variance of each stratum (0 = original Wald from the paper).
# 0.25 chosen by simulation: Wald undercovers in group C (46-69%), k=1 overcovers (~100%)
VARIANCE_PSEUDO_COUNT = 0.25

ESTIMATION_METRICS = {
    "acerto_referencia": "rótulo humano (maioria) = rótulo de referência",
    "acerto_llm": "rótulo humano (maioria) = rótulo consolidado das LLMs",
    "outro_rotulo_possivel": "maioria dos avaliadores indicou outro rótulo possível",
    # RQ4 situations (denominator: all complete documents)
    "benchmark_correct": "humanos convergem para o rótulo de referência",
    "benchmark_mislabeling": "humanos convergem para outra classe",
    "genuine_ambiguity": "maioria escolheu um rótulo e também considera o lado oposto do conflito adequado",
    "unresolved_disagreement": "sem maioria: os três avaliadores escolheram rótulos distintos",
    "insufficient_information": "maioria escolheu 'informação insuficiente'",
    # Extra indicators (do not change the outcome; denominator: complete documents)
    "new_class_accepted": "classe fora do conflito (nem referência, nem LLMs, nem a da maioria) tem apoio da maioria",
    "third_class_majority": "maioria escolheu classe que não é a referência nem a das LLMs (só grupos A e B)",
    # Split of support between reference and LLMs (support ≥ 2, with or without majority; the four sum to 1).
    # Shown only for group B, where the reference is the LLM minority
    "support_reference_only": "só a referência tem apoio da maioria",
    "support_llm_only": "só o rótulo das LLMs tem apoio da maioria",
    "support_both": "referência e rótulo das LLMs têm apoio da maioria",
    "support_neither": "nem a referência nem o rótulo das LLMs têm apoio da maioria",
    # Note: acerto_referencia and acerto_llm count documents without majority as 0
}

AGREEMENT_GROUPS = {
    "A": "as três LLMs concordam entre si e divergem do rótulo de referência",
    "B": "duas LLMs divergem do rótulo de referência e uma concorda com ele",
    "C": "as três LLMs concordam entre si e com o rótulo de referência",
}

# =============================================================================
# MATERIALS
# =============================================================================

# Evaluators of each dataset (3 per dataset; the majority is computed among them); anonymous logins
EVALUATORS_BY_DATASET = {
    "books": ["books_1", "books_2", "books_3"],
    "dblp": ["dblp_1", "dblp_2", "dblp_3"],
}
# Who is who (only on the administrator screen): HV_EVALUATOR_<LOGIN>_NAME in .env; without it the login is shown
# All evaluators (login and access codes)
EVALUATORS = [name for names in EVALUATORS_BY_DATASET.values() for name in names]

# Extra rotulo_escolhido option for text without enough information / outside the taxonomy
INSUFFICIENT_INFO_OPTION = "não é possível decidir com este texto"

# =============================================================================
# WEB INTERFACE
# =============================================================================

# Guide notes shown to the evaluator (from the pilot feedback)
GUIDE_NOTES = {
    "books": [
        "Avalie só pelo que está escrito no texto. Se você só reconheceria o rótulo por já conhecer o livro, "
        "use \"não é possível decidir com este texto\".",
        "Marcações como \"#2\", \"vol. 3\" ou \"(série, #1)\" indicam livros de uma série e aparecem em qualquer "
        "gênero; sozinhas, não indicam quadrinhos.",
        "\"romance\" aqui é o gênero de histórias de amor, e não \"romance\" no sentido de livro de ficção.",
        "Muitos livros combinam gêneros (por exemplo, mistério para jovens). Escolha o que melhor descreve o texto "
        "na etapa 1 e indique o outro na etapa 2.",
    ],
    "dblp": [
        "Avalie só pelo que está escrito no texto (título e resumo), e não pelo que você sabe sobre o artigo ou o evento.",
        "Se o artigo cruza áreas (por exemplo, visão computacional e computação gráfica), escolha a área principal na "
        "etapa 1 e indique a outra na etapa 2.",
    ],
}

# Datasets run through the interface; the date of each experiment comes from .env
# (HV_EXPERIMENT_<DATASET>, e.g., HV_EXPERIMENT_BOOKS=2026-09-13_07-19-54)
VALIDATION_DATASETS = ["books", "dblp"]

# Interface SQLite database (answers, rounds and sessions), in data/validacao_humana/
INTERFACE_DB_NAME = "validacao_humana.db"
# When a round closes, opens the next one automatically if some group has not stopped yet
AUTO_START_NEXT_ROUND = True
# With all three complete, the round closes automatically after this window without new answers
# (time for review; 0 disables automatic closing)
REVIEW_WINDOW_MINUTES = 5
AUTO_CLOSE_CHECK_SECONDS = 30
# Email notice when a round closes (credentials in .env: HV_NOTIFY_EMAIL + HV_RESEND_* or HV_SMTP_*)
SMTP_DEFAULT_HOST = "smtp.gmail.com"
SMTP_DEFAULT_PORT = 587
# Resend (HTTPS): used when HV_RESEND_API_KEY exists, since Railway Hobby blocks SMTP.
# The test sender only delivers to the email that owns the Resend account
RESEND_API_URL = "https://api.resend.com/emails"
RESEND_DEFAULT_SENDER = "Validação humana <onboarding@resend.dev>"
INTERFACE_HOST = "0.0.0.0"
INTERFACE_PORT = 8001
# Access codes come from .env (never from the repository):
#   HV_ADMIN_CODE=<administrator code>
#   HV_EVALUATOR_<LOGIN>_CODE=<code>  (one variable per evaluator, e.g., HV_EVALUATOR_BOOKS_1_CODE)
ADMIN_USER = "admin"

# id_anonimo prefix (fallback: first two letters of the dataset)
ID_PREFIXES = {"books": "BK", "dblp": "DB"}

# Guide examples: N per class, drawn from the shortest texts of group C
EXAMPLES_PER_CLASS = 3
EXAMPLE_LENGTH_QUANTILE = 0.25
EXAMPLE_MAX_CHARS = 500

# Supporting descriptions in the guide, written from the class name in
# LABEL_MEANINGS (not taken from the documentation); the label used is always the canonical name
CLASS_DEFINITIONS = {
    "books": {
        "0": "Livros infantis: histórias, contos ou livros ilustrados voltados a crianças, com linguagem simples.",
        "1": "Quadrinhos, graphic novels e mangás: obras narradas por arte sequencial (desenhos e balões). "
             "Só escolha quando o texto indicar esse formato; número de volume ou de série sozinho não indica quadrinhos.",
        "2": "Fantasia e sobrenatural: mundos mágicos, criaturas míticas, vampiros, lobisomens, bruxas ou poderes sobrenaturais.",
        "3": "História e biografia: não ficção sobre fatos históricos ou sobre a vida de pessoas reais (biografias, memórias).",
        "4": "Crime, mistério e suspense: investigações, crimes, detetives, conspirações e tramas de tensão.",
        "5": "Poesia: coletâneas de poemas ou obras escritas em verso.",
        "6": "Romance como gênero romântico (love story): a trama gira em torno de um relacionamento amoroso. "
             "Não confundir com \"romance\" no sentido de livro de ficção em geral.",
        "7": "Jovem adulto: ficção voltada a adolescentes, com protagonistas jovens e temas de amadurecimento.",
    },
    "dblp": {
        "0": "Visão computacional: análise e interpretação de imagens e vídeos (reconhecimento, detecção, segmentação, rastreamento).",
        "1": "Linguística computacional: processamento automático de linguagem natural, de texto ou de fala.",
        "2": "Engenharia biomédica: computação e engenharia aplicadas à medicina e à biologia (sinais fisiológicos, imagens médicas, dispositivos).",
        "3": "Engenharia de software: processos, métodos e ferramentas de desenvolvimento, teste, manutenção e verificação de software.",
        "4": "Computação gráfica: modelagem, renderização, animação e visualização de objetos e cenas.",
        "5": "Mineração de dados: descoberta de padrões em grandes bases de dados (agrupamento, regras de associação, recomendação).",
        "6": "Segurança e criptografia: proteção de sistemas e dados, protocolos criptográficos, ataques e privacidade.",
        "7": "Processamento de sinais: análise, filtragem, codificação e transmissão de sinais (áudio, comunicações, sensores).",
        "8": "Robótica: percepção, planejamento, controle e navegação de robôs e sistemas autônomos.",
        "9": "Teoria da computação: algoritmos, complexidade, lógica e fundamentos matemáticos da computação.",
    },
}
