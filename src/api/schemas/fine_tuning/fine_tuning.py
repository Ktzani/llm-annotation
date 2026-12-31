from pydantic import BaseModel, Field
from typing import Any, Literal, Optional
from datetime import datetime

from src.api.schemas.fine_tuning.dataset import FineTuningDatasetConfig
from src.api.schemas.fine_tuning.hyperparams import FineTuningHyperparams
from src.api.schemas.fine_tuning.instance_selection import FineTuningInstanceSelectionConfig

class FineTuningRequest(BaseModel):
    """Configuração completa para um job de fine-tuning"""

    dataset: FineTuningDatasetConfig = Field(
        default_factory=FineTuningDatasetConfig, 
        description="Configuração do dataset para fine-tuning"
    )
    
    hyperparams: FineTuningHyperparams = Field(
        default_factory=FineTuningHyperparams, 
        description="Hiperparâmetros de treinamento"
    )
    
    instance_selection: FineTuningInstanceSelectionConfig = Field(
        default_factory=FineTuningInstanceSelectionConfig,
        description="Configuração da filtragem por seleção de instâncias (biO-IS)",
    )

    model_name: str = Field(
        default="roberta-base",
        description="Modelo base para fine-tuning"
    )

    run_name: Optional[str] = Field(
        default=None,
        description=(
            "Nome da execução. Cada fine-tuning é salvo em finetuning/vN_<run_name>/ sem "
            "sobrescrever os anteriores. Vazio: <modelo>_<modo>[_<seleção de instâncias>]."
        ),
    )

    resume_from: Optional[str] = Field(
        default=None,
        description=(
            "Pasta da execução em finetuning/ a retomar dos checkpoints (ex.: 'v4_roberta-base'). "
            "Cada fold continua do último checkpoint salvo. None (default) cria uma nova vN_."
        ),
        examples=[None, "v4_roberta-base"],
    )

    export_dir: Optional[str] = Field(
        default=None,
        description=(
            "Pasta para onde cada execução concluída é copiada sem os pesos (final_model/ e checkpoints), "
            "mantendo <dataset>/<data>/finetuning/vN_<run_name>/. None (default) não copia."
        ),
        examples=[None, "data/results_corrected"],
    )

    run_type: str = Field(
        default="cross-validation",
        description="Tipo de execução: 'cross-validation' ou 'single' (teste rápido)",
    )

    training_mode: Literal[
        "aggregated", "aggregated_replicated", "perspectivism", "soft_labels", "label_smoothing", "shuffled_minority",
        "permuted_minority", "restricted_permuted_minority",
    ] = Field(
        default="aggregated",
        description=(
            "Regime de rotulagem do treino: 'aggregated' (voto majoritário, uma linha por texto), "
            "'aggregated_replicated' (voto majoritário repetido 3× — controle da repetição), "
            "'perspectivism' (uma linha por anotação de LLM), 'soft_labels' (uma linha por texto "
            "com a distribuição dos votos) e os controles 'label_smoothing' (nos 2x1, a fração da minoria "
            "dividida igualmente entre todas as outras classes) e 'shuffled_minority' (nos 2x1, a fração da "
            "minoria numa única classe sorteada por texto, ≠ majoritária, com semente fixa) e 'permuted_minority' "
            "(nos 2x1 do treino de cada fold, a minoria permutada entre os textos do mesmo bloco (majoritária, LLM dissidente)) e "
            "'restricted_permuted_minority' (a mesma permutação, só nos 2x1 do treino cuja majoritária é o rótulo do benchmark; "
            "único regime que usa o rótulo do benchmark dos textos de treino). "
            "Textos com voto inválido (-1) de alguma LLM ficam de fora em todos."
        ),
    )

    max_parallel_folds: int = Field(default=4, description="Número máximo de folds a serem processados em paralelo (apenas para 'cross-validation')")

class FineTuningStatus(BaseModel):
    """Status de um job de fine-tuning"""

    job_id: str
    status: str = "queued"  # queued | running | cancelling | cancelled | completed | failed
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = 0.0
    message: str = ""
    results: Optional[Any] = None