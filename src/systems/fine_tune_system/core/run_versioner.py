"""
Run Versioner - Versions the fine-tuning runs of the same annotation
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional
from loguru import logger


class FineTuningRunVersioner:
    """
    Versions the fine-tuning runs inside <annotation>/finetuning/
    Responsibilities: generate the vN_<name> name, create the folder without overwriting and save the config used
    """

    VERSION_PATTERN = re.compile(r"v(\d+)_")
    CONFIG_FILE = "config.json"

    def __init__(self, finetuning_dir: Path):
        self.finetuning_dir = Path(finetuning_dir)
        self.finetuning_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def default_run_name(
        model_name: str,
        training_mode: str,
        run_type: str,
        instance_selection_method: Optional[str] = None,
    ) -> str:
        """Descriptive name: <model>_<mode>[_<selection>][_single]"""
        parts = [model_name.split("/")[-1], training_mode]
        if instance_selection_method:
            parts.append(instance_selection_method)
        if run_type == "single":
            parts.append("single")
        return "_".join(parts)

    def next_version(self) -> int:
        """Next version number based on the existing vN_ folders"""
        versions = [
            int(match.group(1))
            for path in self.finetuning_dir.iterdir()
            if path.is_dir() and (match := self.VERSION_PATTERN.match(path.name))
        ]
        return max(versions, default=0) + 1

    def create_run_dir(self, run_name: str) -> Path:
        """
        Creates the vN_<run_name> folder of the new run

        Returns:
            Path of the created folder (never reuses an existing one)
        """
        slug = self._slugify(run_name)

        # exist_ok=False: two concurrent jobs never land on the same version
        while True:
            run_dir = self.finetuning_dir / f"v{self.next_version()}_{slug}"
            try:
                run_dir.mkdir()
                logger.info(f"Versão do fine-tuning: {run_dir.name}")
                return run_dir
            except FileExistsError:
                continue

    def resume_run_dir(self, run_dir_name: str) -> Path:
        """Folder of an existing run to resume (keeps the original config.json)"""
        run_dir = self.finetuning_dir / run_dir_name
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Execução a retomar não encontrada: {run_dir}")
        logger.info(f"Retomando o fine-tuning: {run_dir.name}")
        return run_dir

    def save_config(self, run_dir: Path, config: Dict[str, Any]) -> Path:
        """Saves the configuration used in the run"""
        config_path = Path(run_dir) / self.CONFIG_FILE
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        return config_path

    @staticmethod
    def _slugify(name: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-")
        if not slug:
            raise ValueError(f"run_name inválido: '{name}'")
        return slug
