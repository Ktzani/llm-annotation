import shutil
import subprocess
from pathlib import Path

from loguru import logger


class RcloneUploader:
    """
    Envia uma pasta local para um remote do rclone (ex.: Google Drive)
    Responsabilidades: rodar o rclone copy e registrar o resultado; uma falha só vai para o log, já que os arquivos continuam no disco
    """

    TIMEOUT_SECONDS = 1800  # um envio travado não pode segurar a fila de jobs

    def __init__(self, remote: str):
        self.remote = remote.rstrip("/")

    def upload(self, local_dir: str | Path, relative_path: str | Path) -> bool:
        target = f"{self.remote}/{Path(relative_path).as_posix()}"
        if shutil.which("rclone") is None:
            logger.warning(f"rclone não encontrado; envio para {target} pulado")
            return False
        try:
            subprocess.run(
                ["rclone", "copy", str(local_dir), target],
                check=True, capture_output=True, text=True, timeout=self.TIMEOUT_SECONDS,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.error(f"Falha ao enviar para {target}: {getattr(e, 'stderr', None) or e}")
            return False
        logger.success(f"Resultados enviados para: {target}")
        return True
