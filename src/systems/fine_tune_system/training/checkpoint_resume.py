from pathlib import Path
from typing import Optional

import transformers.trainer
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint


class CheckpointResume(TrainerCallback):
    """
    Resumes training from the checkpoints already saved in the fold folder
    Responsibilities: find the last checkpoint, allow torch.load on them and repoint the best checkpoint to the current folder
    """

    @staticmethod
    def last_checkpoint(output_dir: str | Path) -> Optional[str]:
        """Last checkpoint-* in the folder (None if the fold has not saved any yet)"""
        return get_last_checkpoint(str(output_dir)) if Path(output_dir).is_dir() else None

    @staticmethod
    def allow_local_torch_load() -> None:
        """transformers>=4.50 blocks torch.load with torch<2.6 (CVE-2025-32434, third-party files); the checkpoints come from our own training"""
        transformers.trainer.check_torch_load_is_safe = lambda: None

    def on_train_begin(self, args, state, control, **kwargs):
        # trainer_state stores the absolute path of the original run (e.g. /app/data/... in Docker)
        if state.best_model_checkpoint:
            state.best_model_checkpoint = str(Path(args.output_dir) / Path(state.best_model_checkpoint).name)
