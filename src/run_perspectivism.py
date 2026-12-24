"""
Entry point: PERSPECTIVISM dataset generation.

Generates the perspectivism dataset (one row per LLM annotation, instead of the aggregated
majority vote) from the `annotations.csv` of an
experiment, saving it to `<results>/<dataset>/<date>/perspectivismo/`.

Materializing the dataset here lets fine-tuning (with
`training_mode="perspectivism"`) reuse it without redoing the operation.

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

from src.systems.llm_annotation_system.perspectivism.pipeline import (
    PerspectivismConfig,
    PerspectivismPipeline,
)


def main() -> None:
    # Static configuration
    dataset_name = "movie_review"
    specific_date = "2026-04-09_13-17-23"
    force = False  # True regenerates even if the dataset already exists

    config = PerspectivismConfig(
        dataset_name=dataset_name,
        specific_date=specific_date,
        force=force,
    )

    df = PerspectivismPipeline(config).run()

    logger.success("Dataset de perspectivismo pronto.")
    logger.info(
        f"Linhas: {len(df)} | Textos únicos: {df['text_id'].nunique()} | "
        f"LLMs: {sorted(df['llm'].unique())}"
    )


if __name__ == "__main__":
    main()
