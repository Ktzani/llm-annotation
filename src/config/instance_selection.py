"""
Configuration of the Instance Selection filtering.

Implements the biO-IS framework (Noise-Oriented and Redundancy-Aware Instance
Selection), by Cunha et al., adapted to filter the data annotated by the LLMs
(aggregated consensus column `resolved_annotation`) before fine-tuning.

Reference:
    Repository: https://github.com/waashk/bio-is
"""

# -----------------------------------------------------------------------------
# Hyperparameters per instance selection method
# -----------------------------------------------------------------------------
INSTANCE_SELECTION_STRATEGIES = {
    "bio-is": {
        "description": (
            "Framework bi-objetivo: remove instâncias redundantes (beta) via "
            "classificador fraco calibrado (Regressão Logística) e instâncias "
            "ruidosas (theta) via critério de entropia das probabilidades."
        ),
        # Redundancy removal rate (fraction of all labeled instances).
        "beta": 0.25,
        # Noise removal rate (fraction of the instances that the weak classifier
        # classifies WRONG).
        "theta": 0.50,
    },
}

# Default method (matches `biois.BIOIS(beta=0.25, theta=0.50)` in the repo).
DEFAULT_IS_METHOD = "bio-is"

# -----------------------------------------------------------------------------
# Text preprocessing (TF-IDF) — mirrors the bio-is preprocessing:
# stopword removal (scikit-learn default list) and dropping of terms that
# appear in fewer than `min_df` documents.
# -----------------------------------------------------------------------------
TFIDF_CONFIG = {
    "stop_words": "english",
    "min_df": 2,
    "sublinear_tf": True,
    "norm": "l2",
}

# -----------------------------------------------------------------------------
# Expected columns in the annotated dataset (generic for the whole framework)
# -----------------------------------------------------------------------------
TEXT_COLUMN = "text"
LABEL_COLUMN = "resolved_annotation"
ID_COLUMN = "text_id"

# Label considered invalid (LLM answered outside the configured categories).
INVALID_LABEL = -1

# Seed for reproducibility (biO-IS is stochastic).
RANDOM_STATE = 42
