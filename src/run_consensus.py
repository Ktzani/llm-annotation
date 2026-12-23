"""
Entry point: aplicação do CONSENSO entre LLMs.

Aplica o consenso sobre as anotações (`annotations.csv`) de um experimento,
limpa instâncias inválidas/problemáticas, gera o relatório de concordância
(pairwise / Cohen / Fleiss) e exporta o dataset consolidado em
`<results>/<dataset>/<date>/consensus/dataset_consenso.csv`.

A análise gráfica (calibração, ECE/BBS, heatmaps) permanece no notebook
`src/notebooks/analise_consenso_llms_extra.ipynb` para análise posterior.

As configurações são definidas estaticamente abaixo.
"""
import sys
from loguru import logger

# Garante UTF-8 no console do Windows (evita UnicodeEncodeError com emojis/acentos).
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    level="INFO",
)

from src.systems.llm_annotation_system.consensus.pipeline import ConsensusConfig, ConsensusPipeline
from src.systems.llm_annotation_system.consensus.pipeline_binary import BinaryConsensusPipeline


def main() -> None:
    # Configuração estática
    mode = "multiclass"  # "multiclass" ou "binary" (anotação sim/não por classe: specific_date dentro de binary/)
    dataset_name = "books"
    specific_date = "latest" 
    consensus_threshold = 0.8
    consensus_strategy = "majority_vote"

    config = ConsensusConfig(
        dataset_name=dataset_name,
        specific_date=specific_date,
        consensus_threshold=consensus_threshold,
        consensus_strategy=consensus_strategy,
    )

    consensus_pipeline = BinaryConsensusPipeline(config) if mode == "binary" else ConsensusPipeline(config)
    result = consensus_pipeline.run()

    df = result["df_full"]
    report = result["report"]
    logger.success("Consenso aplicado.")
    logger.info(
        f"Registros: {len(df)} (dataset de consenso: {len(result['df_with_consensus'])}) | "
        f"Consenso médio: {df['consensus_score'].mean():.2%} | "
        f"Fleiss' Kappa: {report['fleiss_kappa']:.3f} ({report['fleiss_interpretation']})"
    )


if __name__ == "__main__":
    main()
