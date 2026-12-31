"""Regime Comparison - Compares per fold the RQ6 training regimes (and the soft-label controls) with each other and with the benchmark"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from loguru import logger

from src.systems.fine_tune_system.core.run_versioner import FineTuningRunVersioner
from src.systems.fine_tune_system.fine_tune.supervised_fine_tuner import SupervisedFineTuner
from src.systems.fine_tune_system.evaluation.paired_comparator import PairedSystemComparator
from src.utils.get_latest_results_date import get_latest_results_date

REGIMES = ["aggregated", "aggregated_replicated", "perspectivism", "soft_labels", "label_smoothing", "shuffled_minority", "permuted_minority",
           "restricted_permuted_minority"]
BENCHMARK = "benchmark"


class RegimeComparison:
    """
    Gathers the regime runs of each dataset and compares them paired by fold
    Responsibilities: locate the latest run of each regime, build the per-fold metrics (overall and per agreement stratum), read the benchmark and apply the PairedSystemComparator
    """

    REGIMES = REGIMES
    BENCHMARK = BENCHMARK
    # Each contrast isolates one part of RQ6 (diff = A − B)
    REGIME_CONTRASTS = [
        ("aggregated_replicated", "aggregated"),     # effect of replication
        ("perspectivism", "aggregated_replicated"),  # keep the disagreement, same no. of rows
        ("soft_labels", "aggregated"),               # keep the disagreement, one row per text
        ("soft_labels", "perspectivism"),            # two ways of keeping it
        ("soft_labels", "label_smoothing"),          # real minority × mass spread evenly (2x1 only)
        ("soft_labels", "shuffled_minority"),        # real minority × drawn minority (2x1 only)
        ("soft_labels", "permuted_minority"),        # real minority × minority permuted in the block (majority, dissenter)
        ("soft_labels", "restricted_permuted_minority"),  # real minority × minority permuted only where the majority is right
    ]
    BENCHMARK_CONTRASTS = [(BENCHMARK, regime) for regime in REGIMES]
    CALIBRATION_METRICS = ["ece", "brier"]
    STRATA = ["3x0", "2x1"]

    def __init__(
        self,
        results_dir: Path,
        annotation_dates: Dict[str, str],
        benchmark_xlsx: Optional[Path] = None,
        conf: float = 0.95,
        seed: int = 42,
        final_epoch_only: bool = True,
    ):
        self.results_dir = Path(results_dir)
        self.seed = seed  # only runs with this training seed
        self.final_epoch_only = final_epoch_only  # only runs whose folds saved final_model/
        self.annotation_dates = annotation_dates  # dataset → annotation folder (or "latest")
        self.benchmark_xlsx = Path(benchmark_xlsx) if benchmark_xlsx else None
        self.comparator = PairedSystemComparator(conf=conf)
        logger.debug(f"RegimeComparison: {annotation_dates}")

    def annotation_dir(self, dataset: str) -> Path:
        date = self.annotation_dates[dataset]
        if date == "latest":
            date = get_latest_results_date(self.results_dir, dataset)
        return self.results_dir / dataset / date

    @staticmethod
    def run_info(run_dir: Path) -> Tuple[str, bool, bool]:
        """(training_mode, with IS, curve) from config.json or, in old runs without it, from the folder name"""
        config_path = run_dir / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            selection = config.get("instance_selection", {})
            return config.get("training_mode", "aggregated"), bool(selection.get("enabled")), bool(selection.get("sweep"))
        name = run_dir.name
        mode = next((m for m in REGIMES[1:] if m in name), "aggregated")
        return mode, "bio-is" in name, "curva" in name

    @staticmethod
    def run_seed(run_dir: Path) -> int:
        """Training seed from config.json (old runs without it used 42)"""
        config_path = run_dir / "config.json"
        if not config_path.exists():
            return 42
        return json.loads(config_path.read_text(encoding="utf-8")).get("hyperparams", {}).get("seed", 42)

    @staticmethod
    def is_final_epoch_run(run_dir: Path) -> bool:
        """Every fold of the run saved its final weights (final_model/)"""
        folds = [path for path in run_dir.glob("*/fold_*") if path.is_dir()]  # skips permuted_minority_mapping/fold_k.csv
        return bool(folds) and all((fold / SupervisedFineTuner.FINAL_MODEL_DIR).is_dir() for fold in folds)

    def locate_runs(self, dataset: str) -> Dict[str, Path]:
        """Latest completed run (highest vN), without instance selection and with the chosen seed, of each regime"""
        runs = {}
        for results_path in (self.annotation_dir(dataset) / "finetuning").glob("v*/*_fine_tuning_results.json"):
            run_dir = results_path.parent
            mode, with_is, _ = self.run_info(run_dir)
            if mode not in self.REGIMES or with_is or self.run_seed(run_dir) != self.seed:
                continue
            if self.final_epoch_only and not self.is_final_epoch_run(run_dir):
                continue
            if mode not in runs or self._version(run_dir) > self._version(runs[mode]):
                runs[mode] = run_dir

        missing = set(self.REGIMES) - set(runs)
        if missing:
            logger.warning(f"[{dataset}] regimes sem execução concluída: {sorted(missing)}")
        return runs

    @staticmethod
    def _version(run_dir: Path) -> int:
        match = FineTuningRunVersioner.VERSION_PATTERN.match(run_dir.name)
        return int(match.group(1)) if match else -1

    def load_folds(self) -> pd.DataFrame:
        """Long format: dataset, system, metric, fold, value (overall metrics and <metric>_<stratum>)"""
        rows = []
        for dataset in self.annotation_dates:
            for regime, run_dir in self.locate_runs(dataset).items():
                rows += self._run_rows(dataset, regime, run_dir)
            rows += self._benchmark_rows(dataset)
        return pd.DataFrame(rows)

    def _run_rows(self, dataset: str, regime: str, run_dir: Path) -> list:
        results = json.loads(next(run_dir.glob("*_fine_tuning_results.json")).read_text(encoding="utf-8"))
        rows = []
        for fold, metrics in results["folds"].items():
            for metric in ["f1_macro", "accuracy", *self.CALIBRATION_METRICS]:
                if f"eval_{metric}" in metrics:
                    rows.append(self._row(dataset, regime, f"{metric}", fold, metrics[f"eval_{metric}"]))

        by_stratum = results.get("calibration_by_agreement", {}).get("folds", {})
        for fold, strata in by_stratum.items():
            for stratum in self.STRATA:
                for metric in ["f1_macro", *self.CALIBRATION_METRICS]:
                    if stratum in strata:
                        rows.append(self._row(dataset, regime, f"{metric}_{stratum}", fold, strata[stratum][metric]))
        return rows

    def _benchmark_rows(self, dataset: str) -> list:
        """Per-fold macro-F1 of RoBERTa with benchmark labels (`effect-fold` sheet: columns mac0…mac9)"""
        if self.benchmark_xlsx is None:
            return []
        sheet = pd.read_excel(self.benchmark_xlsx, sheet_name="effect-fold")
        match = sheet[(sheet["dataset"] == dataset) & sheet["method"].isna()]
        if match.empty:
            logger.warning(f"[{dataset}] benchmark não encontrado em {self.benchmark_xlsx.name}")
            return []
        row = match.iloc[0]
        return [
            self._row(dataset, self.BENCHMARK, "f1_macro", fold, float(row[f"mac{fold}"]))
            for fold in range(10) if f"mac{fold}" in row and pd.notna(row[f"mac{fold}"])
        ]

    @staticmethod
    def _row(dataset: str, system: str, metric: str, fold, value) -> dict:
        return {"dataset": dataset, "system": system, "metric": metric, "fold": int(fold), "value": float(value)}

    def run(self) -> Dict[str, pd.DataFrame]:
        """Tables: folds (long), individual (CI per system) and paired (difference CI + corrected paired t)"""
        folds = self.load_folds()
        paired = [self.comparator.paired(folds, "f1_macro", self.BENCHMARK_CONTRASTS + self.REGIME_CONTRASTS)]
        for metric in self.CALIBRATION_METRICS:
            for name in [metric, *(f"{metric}_{s}" for s in self.STRATA)]:
                paired.append(self.comparator.paired(folds, name, self.REGIME_CONTRASTS, lower_is_better=True))
        for stratum in self.STRATA:
            paired.append(self.comparator.paired(folds, f"f1_macro_{stratum}", self.REGIME_CONTRASTS))

        return {
            "folds": folds,
            "individual": self.comparator.individual(folds),
            "paired": pd.concat([p for p in paired if not p.empty], ignore_index=True),
        }

    def export(self, tables: Dict[str, pd.DataFrame], output_dir: Path) -> Path:
        """Saves comparacao_regimes.json and one CSV per table"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8")

        payload = {
            "descricao": "RQ6 — regimes de treino pareados por fold (IC 95% t de Student; t pareado com Bonferroni/BH por métrica)",
            "nivel_confianca": self.comparator.conf,
            "convencao_diff": "system_a − system_b (ECE/Brier: negativo ⇒ system_a melhor)",
            "anotacoes": {ds: self.annotation_dir(ds).name for ds in self.annotation_dates},
            **{name: json.loads(table.to_json(orient="records")) for name, table in tables.items()},
        }
        path = output_dir / "comparacao_regimes.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.success(f"Comparação dos regimes salva em: {output_dir}")
        return path
