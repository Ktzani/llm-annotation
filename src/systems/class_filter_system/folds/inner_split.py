"""
Inner split of the training set of an outer fold.

The training set is split into `n_inner_folds` chunks; a designated chunk
(`holdout_fold_index`) is left out (held-out) and the others form the training
set of the Phase 1 classifier. The held-out is what the LLM annotates and where
recall@k is measured — no leakage, since the classifier never sees it.

Uses `StratifiedKFold` (seeded), falling back to `KFold` when some class is too
rare to stratify.
"""
from typing import Tuple

import pandas as pd
from loguru import logger
from sklearn.model_selection import KFold, StratifiedKFold


def inner_split(
    df_train: pd.DataFrame,
    n_inner_folds: int,
    holdout_fold_index: int,
    random_state: int,
    label_column: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits `df_train` into (fit_part, holdout_part).

    Parameters
    ----------
    df_train : DataFrame
        Training set of the outer fold (with text and label columns).
    n_inner_folds : int
        Number of inner chunks.
    holdout_fold_index : int
        Index (0-based) of the chunk used as held-out.
    random_state : int
        Split seed.
    label_column : str
        Label column used for stratification.

    Returns
    -------
    (df_fit, df_holdout) : Tuple[DataFrame, DataFrame]
        Both with the ORIGINAL index of `df_train` preserved (any reset_index is
        left to the caller).
    """
    if not 0 <= holdout_fold_index < n_inner_folds:
        raise ValueError(
            f"holdout_fold_index={holdout_fold_index} fora do range "
            f"[0, {n_inner_folds - 1}]."
        )

    y = df_train[label_column].to_numpy()

    min_class_count = df_train[label_column].value_counts().min()
    if min_class_count >= n_inner_folds:
        splitter = StratifiedKFold(
            n_splits=n_inner_folds, shuffle=True, random_state=random_state
        )
        splits = splitter.split(df_train, y)
        logger.info(
            f"Split interno estratificado: {n_inner_folds} pedaços "
            f"(classe mais rara tem {min_class_count} exemplos)"
        )
    else:
        splitter = KFold(
            n_splits=n_inner_folds, shuffle=True, random_state=random_state
        )
        splits = splitter.split(df_train)
        logger.warning(
            f"Classe mais rara tem {min_class_count} < {n_inner_folds} exemplos — "
            f"caindo para KFold (sem estratificação)."
        )

    fit_idx, holdout_idx = None, None
    for i, (fit_i, holdout_i) in enumerate(splits):
        if i == holdout_fold_index:
            fit_idx, holdout_idx = fit_i, holdout_i
            break

    df_fit = df_train.iloc[fit_idx]
    df_holdout = df_train.iloc[holdout_idx]

    logger.info(
        f"Split interno: fit={len(df_fit)} textos | held-out={len(df_holdout)} textos"
    )
    return df_fit, df_holdout
