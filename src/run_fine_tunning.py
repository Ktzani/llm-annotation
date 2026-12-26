"""
Controlled RoBERTa fine-tuning (GT vs LLM Consensus)

This script fine-tunes RoBERTa models, comparing results
between ground truth and LLM annotation consensus. The settings (including the
`instance_selection` block) are loaded from an experiment JSON.
"""

import sys
from pathlib import Path
from loguru import logger

# Logger configuration
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    level="INFO"
)

from src.systems.fine_tune_system.pipeline import FineTuningPipeline, FineTuningConfig


def main():
    """Runs the fine-tuning of the experiment set in `job` (path under src/api/experiments/fine_tuning/, without .json)"""
    job = "final_experiments/epoca_final/02_books_regime_majoritario"
    config_path = Path("src/api/experiments") / "fine_tuning" / f"{job}.json"
    if not config_path.exists():
        logger.error(f"Configuração de fine-tuning não encontrada: {config_path}")
        return

    config = FineTuningConfig(experiment_config=str(config_path))

    pipeline = FineTuningPipeline(config)
    results = pipeline.run(
        run_type=config.run_type,
        max_parallel_folds=config.max_parallel_folds,
    )

    return results


if __name__ == "__main__":
    main()
