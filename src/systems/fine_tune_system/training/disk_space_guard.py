import shutil
from pathlib import Path

from loguru import logger


class DiskSpaceGuard:
    """
    Recusa iniciar um treino sem espaço em disco para o seu pico de uso
    Responsabilidades: comparar o espaço livre com o pico, descontando o que a execução já gravou (retomada)
    """

    GIB = 1024 ** 3
    PEAK_GB = 30  # 10 folds de roberta-base, 5 em paralelo: checkpoints de retomada + pesos finais (~23 GiB) com folga

    def __init__(self, peak_gb: float = PEAK_GB):
        self.peak_gb = peak_gb

    def check(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        free = shutil.disk_usage(output_dir).free
        used = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
        needed = self.peak_gb * self.GIB - used
        if free < needed:
            raise RuntimeError(
                f"Espaço em disco insuficiente em {output_dir}: {free / self.GIB:.1f} GiB livres, {needed / self.GIB:.1f} GiB necessários"
            )
        logger.info(f"Espaço em disco: {free / self.GIB:.1f} GiB livres (necessários {max(needed, 0) / self.GIB:.1f} GiB)")
