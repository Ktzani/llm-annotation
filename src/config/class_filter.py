"""
Class Filter configuration (Phase 1 of the 2-phase annotation).

A lightweight classifier, trained on the annotated data (in this version, the ground truth
of the training set), reduces the class space shown to the LLM: instead of
all classes, only the top-k most likely ones per text. The LLM stays
zero-shot — the only change is the size of the class list.

All supervision lives here, in the classifier. No probability, ranking or
labeled example is injected into the prompt.
"""

# -----------------------------------------------------------------------------
# Class filter strategies (pluggable via factory.get_class_filter)
# -----------------------------------------------------------------------------
CLASS_FILTER_STRATEGIES = {
    "logistic_regression": {
        "description": (
            "Regressão Logística sobre TF-IDF. Devolve as top-k classes mais "
            "prováveis por texto (predict_proba). Primeira implementação do "
            "filtro plugável."
        ),
        # LogisticRegression hyperparameters (same as the weak classifier of
        # biO-IS, for consistency with the rest of the repository).
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
    },
}

# Default filter method.
DEFAULT_CLASS_FILTER_METHOD = "logistic_regression"

# Default k (no. of candidate classes shown to the LLM in Phase 2).
DEFAULT_K = 3

# k values swept in the recall@k report (validation — does not involve the LLM).
DEFAULT_K_SWEEP = [2, 3, 4, 5]

# Internal split of the training set (Phase 1): no. of chunks and which one is
# held out (the LLM annotates that chunk; the classifier trains on the others).
DEFAULT_N_INNER_FOLDS = 5
DEFAULT_HOLDOUT_FOLD_INDEX = 0

# Pattern of the outer fold files on the HF Hub (same convention as fine-tuning).
DEFAULT_TRAIN_FOLD_PATTERN = "train_fold_{fold}.parquet"

# Seed for reproducibility (internal split and classifier).
RANDOM_STATE = 42
