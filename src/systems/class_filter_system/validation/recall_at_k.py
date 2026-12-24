"""
Recall@k — Phase 2 ceiling.

`recall@k` is the fraction of texts whose true label is among the k most likely
classes of the Phase 1 classifier. Since the LLM only sees those k classes, what
the filter discards is unrecoverable: `recall@k` is the Phase 2 accuracy ceiling.

We report TWO versions:
- `recall_at_k` (MICRO): fraction of instances — ceiling of **accuracy**. Weighted
  per instance, so the majority classes dominate.
- `recall_at_k_macro` (MACRO): recall@k per class, then mean across classes —
  ceiling of **f1-macro**. On an imbalanced dataset it is the coherent version (each
  class weighs the same).

Everything here is measured on the SAME held-out and with the SAME `predict_proba`
that generate the LLM candidates — otherwise the "ceiling" does not match what the LLM faces.
"""
from typing import List

import numpy as np
import pandas as pd


def recall_at_k_sweep(
    y_true: List[int],
    proba: np.ndarray,
    classes: List[int],
    k_values: List[int],
) -> pd.DataFrame:
    """
    Computes recall@k for several k from a single `predict_proba` matrix.

    Parameters
    ----------
    y_true : list of true (canonical) labels of the held-out.
    proba : matrix (n_texts x n_classes), columns aligned to `classes`.
    classes : canonical labels in the order of the `proba` columns.
    k_values : list of k's to evaluate.

    Returns
    -------
    DataFrame with columns: k, recall_at_k (micro), recall_at_k_macro, n_texts.
    """
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    n_texts = len(y_true)

    # position of the column matching each text's true label
    class_to_col = {int(c): j for j, c in enumerate(classes)}

    # ranking of the classes by probability (desc) for each text
    ranking = np.argsort(proba, axis=1)[:, ::-1]  # (n_texts x n_classes) of column indices

    gt_classes = sorted(set(int(v) for v in y_true))  # classes present in the held-out

    rows = []
    n_classes = len(classes)
    for k in k_values:
        k_eff = min(k, n_classes)
        topk_cols = ranking[:, :k_eff]  # top-k columns per text

        # hit per instance: true label (unseen in training → never in the top-k)
        hit = np.zeros(n_texts, dtype=bool)
        for i in range(n_texts):
            true_col = class_to_col.get(int(y_true[i]))
            if true_col is not None and true_col in topk_cols[i]:
                hit[i] = True

        micro = hit.mean() if n_texts else 0.0
        # MACRO: recall@k per class, mean across the classes present
        per_class = [hit[y_true == c].mean() for c in gt_classes]
        macro = float(np.mean(per_class)) if per_class else 0.0

        rows.append({
            "k": k,
            "recall_at_k": micro,          # micro (accuracy ceiling)
            "recall_at_k_macro": macro,    # macro (f1-macro ceiling)
            "n_texts": n_texts,
        })

    return pd.DataFrame(rows)
