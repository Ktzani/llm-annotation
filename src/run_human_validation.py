"""
Entry point: HUMAN VALIDATION (incremental sampling by rounds and estimation).

Modes (`mode` in main):
    "interface"   Starts the web interface (evaluators + administrator tracking);
                  answers in SQLite, rounds opened/closed from the /admin screen.
                  Access codes in .env (HV_ADMIN_CODE, HV_EVALUATOR_<LOGIN>_CODE).
    "rodada"      Generates in `data/validacao_humana/<dataset>/<date>/` the evaluator
                  guide and, for the requested round, the blind spreadsheets (one per
                  evaluator) and the internal answer key.
    "estimativa"  Reads the filled spreadsheets of all rounds and recomputes θ̂, CI
                  and MoE per group, showing which groups still need a round.

Flow of each round:
    1. mode = "rodada" with `round_number = None` generates the next round
       (round 1 has INITIAL_ROUND_SIZE per group; the following ones, `increment_size`);
       `round_number = k` regenerates round k (same documents and order;
       existing spreadsheets are not overwritten)
    2. The filled spreadsheets go back to `validacao_humana/rodada_XX/` with the same name
    3. mode = "estimativa" recomputes the estimates; the next round is only drawn
       after that and only for the groups that have not stopped yet

The settings are defined statically below.
"""
import os
import sys

import uvicorn
from dotenv import load_dotenv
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

from src.config.human_validation import INTERFACE_HOST, INTERFACE_PORT
from src.systems.human_validation_system.estimation.pipeline import (
    HumanValidationEstimationConfig,
    HumanValidationEstimationPipeline,
)
from src.systems.human_validation_system.interface.api.core.settings import InterfaceSettings
from src.systems.human_validation_system.pipeline import (
    DEFAULT_RESULTS_DIR,
    HumanValidationConfig,
    HumanValidationPipeline,
)


def run_interface(experiments: dict, increment_size: int) -> None:
    load_dotenv()
    # reload requires the factory by import: the static configuration reaches it via the environment
    for dataset, date in experiments.items():
        os.environ[InterfaceSettings.experiment_variable(dataset)] = date
    os.environ["HV_RESULTS_DIR"] = DEFAULT_RESULTS_DIR
    os.environ["HV_INCREMENT_SIZE"] = str(increment_size)
    settings = InterfaceSettings.from_env()  # validates the .env codes before starting
    logger.info(f"Interface em http://localhost:{INTERFACE_PORT} (banco: {settings.db_path}); recarrega ao salvar .py")
    uvicorn.run(
        "src.systems.human_validation_system.interface.api.server:create_app_from_env",
        factory=True,
        host=INTERFACE_HOST,
        port=INTERFACE_PORT,
        reload=True,
        reload_dirs=["src"],
    )


def run_round(experiments: dict, round_number, increment_size: int) -> None:
    for dataset_name, specific_date in experiments.items():
        config = HumanValidationConfig(
            dataset_name=dataset_name,
            specific_date=specific_date,
            increment_size=increment_size,
        )
        HumanValidationPipeline(config).run(round_number=round_number)


def run_estimate(experiments: dict) -> None:
    for dataset_name, specific_date in experiments.items():
        config = HumanValidationEstimationConfig(dataset_name=dataset_name, specific_date=specific_date)
        HumanValidationEstimationPipeline(config).run()


def main() -> None:
    # Static configuration
    mode = "interface"  # "interface" | "rodada" | "estimativa"
    experiments = {
        "books": "2026-09-13_07-19-54",
        "dblp": "2026-09-13_18-46-30",
    }
    round_number = None  # None = next round; k = regenerates round k
    increment_size = 10  # documents per group in the rounds after the 1st

    if mode == "interface":
        run_interface(experiments, increment_size)
    elif mode == "rodada":
        run_round(experiments, round_number, increment_size)
    elif mode == "estimativa":
        run_estimate(experiments)
    else:
        raise ValueError(f"mode inválido: {mode}")


if __name__ == "__main__":
    main()
