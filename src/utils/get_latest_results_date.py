from pathlib import Path

def get_latest_results_date(results_dir: str, dataset_name: str) -> str:
    results_dir = Path(results_dir)
    results_dataset_path = results_dir.joinpath(dataset_name)
    # Annotation folders only: skips files (intermediate.csv) and the two_phase and binary folders
    candidates = [
        p for p in results_dataset_path.iterdir()
        if p.is_dir() and p.name not in ("two_phase", "binary")
    ]
    latest_date = max(candidates, key=lambda p: p.stat().st_mtime)
    return latest_date.name
