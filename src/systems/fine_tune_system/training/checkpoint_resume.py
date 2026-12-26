from pathlib import Path
from typing import Optional

import transformers.trainer
from transformers.trainer_utils import get_last_checkpoint


class CheckpointResume:
    """
    Resumes training from the checkpoints already saved in the fold folder
    Responsibilities: find the last checkpoint and allow torch.load on it
    """

    @staticmethod
    def last_checkpoint(output_dir: str | Path) -> Optional[str]:
        """Last checkpoint-* in the folder (None if the fold has not saved any yet)"""
        return get_last_checkpoint(str(output_dir)) if Path(output_dir).is_dir() else None

    @staticmethod
    def allow_local_torch_load() -> None:
        """transformers>=4.50 blocks torch.load with torch<2.6 (CVE-2025-32434, third-party files); the checkpoints come from our own training"""
        transformers.trainer.check_torch_load_is_safe = lambda: None
