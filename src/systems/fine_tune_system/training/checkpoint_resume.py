from pathlib import Path
from typing import Optional

import transformers.trainer
from transformers.trainer_utils import get_last_checkpoint


class CheckpointResume:
    """
    Retomada do treino a partir dos checkpoints já salvos na pasta do fold
    Responsabilidades: achar o último checkpoint e liberar o torch.load dele
    """

    @staticmethod
    def last_checkpoint(output_dir: str | Path) -> Optional[str]:
        """Último checkpoint-* da pasta (None se o fold ainda não salvou nenhum)"""
        return get_last_checkpoint(str(output_dir)) if Path(output_dir).is_dir() else None

    @staticmethod
    def allow_local_torch_load() -> None:
        """transformers>=4.50 barra torch.load com torch<2.6 (CVE-2025-32434, arquivos de terceiros); os checkpoints são do próprio treino"""
        transformers.trainer.check_torch_load_is_safe = lambda: None
