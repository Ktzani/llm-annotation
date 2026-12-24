"""
Entry point: Instance Selection filtering (biO-IS).

Applies the biO-IS technique (waashk/bio-is) to remove redundant and
noisy instances from the LLM-annotated dataset (consensus column `resolved_annotation`),
producing a filtered set for fine-tuning.

Modes: "single" (one selection) or "sweep" (varies one parameter, e.g., beta, and saves the retention of each value
to instance_selection/sweep_<param>.csv; the selections are versioned and fine-tuning reuses them).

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

from src.systems.instance_selection_system.pipeline import InstanceSelectionConfig, InstanceSelectionPipeline


def run_single(config: InstanceSelectionConfig) -> None:
    """One selection with the config params"""
    result = InstanceSelectionPipeline(config).run()

    s = result.stats
    logger.success("Filtragem concluída.")
    logger.info(
        f"Mantidas: {s['kept_instances']} | Removidas: {s['removed_instances']} "
        f"(redundantes: {s['removed_redundant']}, ruidosas: {s['removed_noise']}) | "
        f"Redução: {s['reduction_rate']:.2%}"
    )


def run_sweep(config: InstanceSelectionConfig, param: str, values: list) -> None:
    """Varies one parameter (others fixed in the config) and measures the retention on the fine-tuning training set"""
    summary = InstanceSelectionPipeline(config).sweep(param, values)
    columns = [param, "kept_instances", "retention", "removed_redundant", "removed_noise"]
    logger.info(f"Retenção por {param}:\n{summary[columns].to_string(index=False)}")


def main() -> None:
    # Static configuration
    mode = "sweep"  # "single" | "sweep"
    dataset_name = "books"
    specific_date = "latest"
    method = "bio-is"
    params = {"beta": 0.25, "theta": 0.5}

    # Sweep: varies `sweep_param`, keeping the other params above
    sweep_param = "beta"
    sweep_values = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]

    config = InstanceSelectionConfig(
        dataset_name=dataset_name,
        specific_date=specific_date,
        method=method,
        params=params,
    )

    if mode == "sweep":
        run_sweep(config, sweep_param, sweep_values)
    else:
        run_single(config)


if __name__ == "__main__":
    main()
