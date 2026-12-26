import shutil
from pathlib import Path
from typing import Optional

from loguru import logger

from src.systems.fine_tune_system.core.rclone_uploader import RcloneUploader


class RunExporter:
    """
    Copia uma execução concluída, sem os pesos do modelo, para outra pasta de resultados e, opcionalmente, para um remote do rclone
    Responsabilidades: manter o caminho <dataset>/<date>/finetuning/vN_ e deixar de fora final_model/ e checkpoint-*
    """

    EXCLUDED = ("final_model", "checkpoint-*")

    def __init__(self, results_dir: str | Path, export_dir: str | Path, remote: Optional[str] = None):
        self.results_dir = Path(results_dir).resolve()
        self.export_dir = Path(export_dir).resolve()
        self.remote = remote

    def export(self, run_dir: str | Path) -> Path:
        run_dir = Path(run_dir).resolve()
        relative_path = run_dir.relative_to(self.results_dir)
        destination = self.export_dir / relative_path
        shutil.copytree(run_dir, destination, ignore=shutil.ignore_patterns(*self.EXCLUDED), dirs_exist_ok=True)
        logger.success(f"Resultados copiados sem os pesos para: {destination}")
        if self.remote:
            RcloneUploader(self.remote).upload(destination, relative_path)
        return destination
