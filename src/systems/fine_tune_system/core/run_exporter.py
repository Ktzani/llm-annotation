import shutil
from pathlib import Path

from loguru import logger


class RunExporter:
    """
    Copies a finished run, without the model weights, to another results folder
    Responsibilities: keep the <dataset>/<date>/finetuning/vN_ path and leave out final_model/ and checkpoint-*
    """

    EXCLUDED = ("final_model", "checkpoint-*")

    def __init__(self, results_dir: str | Path, export_dir: str | Path):
        self.results_dir = Path(results_dir).resolve()
        self.export_dir = Path(export_dir).resolve()

    def export(self, run_dir: str | Path) -> Path:
        run_dir = Path(run_dir).resolve()
        destination = self.export_dir / run_dir.relative_to(self.results_dir)
        shutil.copytree(run_dir, destination, ignore=shutil.ignore_patterns(*self.EXCLUDED), dirs_exist_ok=True)
        logger.success(f"Resultados copiados sem os pesos para: {destination}")
        return destination
