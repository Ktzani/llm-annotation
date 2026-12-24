from pathlib import Path

from loguru import logger


def clean_checkpoints(root_dir: str | Path, keep_suffixes: tuple[str, ...] = (".json",)) -> int:
    """Deletes from every checkpoint-* folder under root_dir the files not in keep_suffixes (weights, optimizer, scheduler...); returns the freed bytes."""
    freed = 0
    for checkpoint_dir in Path(root_dir).rglob("checkpoint-*"):
        if not checkpoint_dir.is_dir():
            continue
        for file in checkpoint_dir.rglob("*"):
            if file.is_file() and file.suffix not in keep_suffixes:
                freed += file.stat().st_size
                file.unlink()

    logger.info(f"Checkpoints limpos em {root_dir}: {freed / 1024**3:.2f} GB liberados")
    return freed


def main() -> None:
    # Static configuration: root folder to clean (e.g., "data/results/agnews/2026-04-09_13-20-16/finetuning")
    # Do not run on an ongoing fine-tuning: the Trainer reloads the best checkpoint weights at the end
    root_dir = "data/results"

    clean_checkpoints(root_dir)


if __name__ == "__main__":
    main()
