"""
Entry point: applying the CONSENSUS among LLMs.

Applies the consensus to the annotations (`annotations.csv`) of an experiment,
cleans invalid/problematic instances, generates the agreement report
(pairwise / Cohen / Fleiss) and exports the consolidated dataset to
`<results>/<dataset>/<date>/consensus/dataset_consenso.csv`.

The graphical analysis (calibration, ECE/BBS, heatmaps) stays in the notebook
`src/notebooks/analise_consenso_llms_extra.ipynb` for later analysis.

The settings are defined statically below.
"""
import sys
from loguru import logger

# Ensures UTF-8 on the Windows console (avoids UnicodeEncodeError with emojis/accents).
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
    # Static configuration
    mode = "multiclass"  # "multiclass" or "binary" (yes/no annotation per class: specific_date inside binary/)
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
