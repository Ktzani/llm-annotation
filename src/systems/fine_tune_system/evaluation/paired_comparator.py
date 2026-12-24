"""Paired System Comparator - Fold-paired system comparison (95% CI by Student's t and paired t with Bonferroni/BH; optionally with the Nadeau–Bengio correction)"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from statsmodels.stats.multitest import multipletests


class PairedSystemComparator:
    """
    Compares systems evaluated on the same folds (Jain's system comparison method, as in the baseline notebook)
    Responsibilities: individual CI of each system, CI of the fold-paired difference and paired t with multiple-comparison correction
    """

    def __init__(self, conf: float = 0.95, alpha: float = 0.05):
        self.conf = conf
        self.alpha = alpha
        logger.debug(f"PairedSystemComparator: conf={conf} alpha={alpha}")

    def mean_ci(self, values) -> Tuple[float, float, float]:
        """Mean and CI (low, high) via Student's t"""
        x = np.asarray(values, dtype=float)
        m = float(x.mean())
        if len(x) < 2:
            return m, np.nan, np.nan
        h = stats.sem(x) * stats.t.ppf((1 + self.conf) / 2, len(x) - 1)
        return m, m - h, m + h

    def individual(self, folds: pd.DataFrame) -> pd.DataFrame:
        """CI of each system; `folds` in long format: dataset, system, metric, fold, value"""
        rows = []
        for (dataset, metric, system), group in folds.groupby(["dataset", "metric", "system"]):
            m, lo, hi = self.mean_ci(group["value"])
            rows.append({"dataset": dataset, "metric": metric, "system": system, "n_folds": len(group),
                         "mean": m, "ci_low": lo, "ci_high": hi})
        return pd.DataFrame(rows)

    def paired(
        self,
        folds: pd.DataFrame,
        metric: str,
        contrasts: List[Tuple[str, str]],
        lower_is_better: bool = False,
        nb_ratio: Optional[float] = None,
        ci_bonferroni: int = 1,
    ) -> pd.DataFrame:
        """diff = A − B per fold, for each dataset and contrast; multiple-comparison correction within the metric

        nb_ratio: test/train ratio of the Nadeau–Bengio correction (1/9 with 10 folds); None = classic paired t
        ci_bonferroni: no. of comparisons of the Bonferroni adjustment applied to the difference CI (1 = no adjustment)
        """
        data = folds[folds["metric"] == metric]
        rows = []
        for dataset, by_dataset in data.groupby("dataset"):
            wide = by_dataset.pivot_table(index="fold", columns="system", values="value")
            for a, b in contrasts:
                if a not in wide or b not in wide:
                    continue
                pair = wide[[a, b]].dropna()
                diff = pair[a] - pair[b]
                if nb_ratio is None and ci_bonferroni == 1:
                    m, lo, hi = self.mean_ci(diff)
                    p = stats.ttest_rel(pair[a], pair[b]).pvalue if len(pair) >= 2 else np.nan
                else:
                    m, lo, hi, p = self.corrected_diff(diff, nb_ratio, ci_bonferroni)
                rows.append({
                    "dataset": dataset, "metric": metric, "system_a": a, "system_b": b, "n_folds": len(pair),
                    "mean_a": pair[a].mean(), "mean_b": pair[b].mean(),
                    "diff_mean": m, "diff_ci_low": lo, "diff_ci_high": hi,
                    "conclusion": self._conclusion(a, b, lo, hi, lower_is_better),
                    "t_paired_p": p,
                })

        result = pd.DataFrame(rows)
        return self._correct(result) if not result.empty else result

    def corrected_diff(self, diff: pd.Series, nb_ratio: Optional[float], ci_bonferroni: int) -> Tuple[float, float, float, float]:
        """Mean, CI and two-sided p of the difference with Nadeau–Bengio SE, s·√(1/k + n_test/n_train), and CI with Bonferroni"""
        x = np.asarray(diff, dtype=float)
        k, m = len(x), float(x.mean())
        if k < 2:
            return m, np.nan, np.nan, np.nan
        se = x.std(ddof=1) * np.sqrt(1 / k + (nb_ratio or 0.0))  # without nb_ratio: classic SE s/√k
        h = se * stats.t.ppf(1 - (1 - self.conf) / (2 * ci_bonferroni), k - 1)
        p = 2 * stats.t.sf(abs(m) / se, k - 1) if se > 0 else np.nan
        return m, m - h, m + h, float(p)

    @staticmethod
    def _conclusion(a: str, b: str, lo: float, hi: float, lower_is_better: bool) -> str:
        if np.isnan(lo) or lo <= 0 <= hi:
            return "sem diferença detectada (IC contém 0)"  # a CI containing zero does not demonstrate equivalence
        a_better = (lo > 0) != lower_is_better
        return f"{a} melhor" if a_better else f"{b} melhor"

    def _correct(self, result: pd.DataFrame) -> pd.DataFrame:
        """Bonferroni (FWER) and Benjamini-Hochberg (FDR) over the metric's valid p-values"""
        valid = result["t_paired_p"].notna()
        for method, column in [("bonferroni", "p_bonferroni"), ("fdr_bh", "p_bh")]:
            result[column] = np.nan
            if valid.any():
                result.loc[valid, column] = multipletests(result.loc[valid, "t_paired_p"], alpha=self.alpha, method=method)[1]
            result[f"signif_{column[2:]}"] = result[column] < self.alpha
        return result
