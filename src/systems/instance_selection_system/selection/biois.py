"""
biO-IS: Noise-Oriented and Redundancy-Aware Instance Selection.

Faithful port of the algorithm proposed by Cunha et al. (waashk/bio-is,
``src/main/python/iSel/biois.py``), with the following adaptations for
modern scikit-learn and greater robustness:

  * ``LogisticRegression(solver="warn", multi_class="warn")`` -> ``solver="lbfgs"``.
    The ``"warn"`` values were only legacy defaults, removed in recent
    scikit-learn versions.
  * Reallocation of the probabilities to the correct class position via
    ``classifier.classes_`` (replaces the positional insertion of
    ``fix_proba_columns_if_necessary``), equivalent but correct for
    any label set encoded as 0..n-1.
  * ``random_state`` for reproducibility (the algorithm is stochastic).
  * Guards for edge cases (no classifier errors, single class,
    few samples per class).

General idea
------------
Two simultaneous objectives over the training set:

  1. **Redundancy (beta)**: a calibrated weak classifier (Logistic
     Regression) is evaluated via stratified cross-validation (out-of-fold
     predictions). Instances classified CORRECTLY with high confidence are
     "easy"/redundant and get a higher removal probability.

  2. **Noise (theta)**: among the instances classified WRONGLY, low
     entropy of the posterior distribution indicates the classifier is
     confident in a wrong class — a strong noise signal. These instances
     get a higher removal probability (proportional to the inverse of the
     normalized entropy).

References
----------
[1] Washington Cunha, Alejandro Moreo, Andrea Esuli, Fabrizio Sebastiani,
    Leonardo Rocha and Marcos A. Gonçalves. "A Noise-Oriented and
    Redundancy-Aware Instance Selection Framework." ACM TOIS.
[2] Washington Cunha et al. "An Effective, Efficient, and Scalable
    Confidence-based Instance Selection Framework for Transformer-based Text
    Classification." SIGIR'23.
"""
import copy

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_X_y
from loguru import logger

from src.systems.instance_selection_system.core.base import InstanceSelectionMixin


class BIOIS(InstanceSelectionMixin):
    """
    Bi-objective instance selection framework (biO-IS).

    Parameters
    ----------
    beta : float, default=0.25
        Redundancy removal rate (fraction of all labeled instances).
    theta : float, default=0.50
        Noise removal rate (fraction of the instances misclassified
        by the weak classifier).
    n_splits : int, default=5
        Number of folds of the stratified cross-validation. Reduced
        automatically if the minority class has few samples.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    mask : ndarray of bool
        Mask of the selected instances (True = kept).
    sample_indices_ : ndarray
        Positional indices of the selected instances.
    reduction_ : float
        Reduction rate R = (|T| - |S|) / |T|.
    classes_ : ndarray
        Unique labels of the set.
    """

    def __init__(self, beta=0.25, theta=0.50, n_splits=5, random_state=42):
        self.beta = beta
        self.theta = theta
        self.n_splits = n_splits
        self.random_state = random_state

        self.sample_indices_ = []
        self._idx_redundant = np.array([], dtype=int)
        self._idx_noise = np.array([], dtype=int)
        self._rng = np.random.RandomState(random_state)

        # Weak classifier metrics (filled in fitting_alpha).
        self.weak_clf_accuracy = None
        self.weak_clf_f1_macro = None

    # ------------------------------------------------------------------
    # Objective 1 — redundancy: removal probability of the instances
    # classified CORRECTLY (out-of-fold) by the weak classifier.
    # ------------------------------------------------------------------
    def fitting_alpha(self, X, y):
        nrows = X.shape[0]
        self.classes_ = unique_labels(y)
        ncolumns = len(self.classes_)
        proba_everyone = np.zeros((nrows, ncolumns))

        n_splits = self._safe_n_splits(y)
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )

        for train_index, val_index in skf.split(X, y):
            X_train, y_train = X[train_index], y[train_index]
            X_val = X[val_index]

            classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            classifier.fit(X_train, y_train)

            # Reallocates each column to the true class position; classes
            # missing from the training fold get probability 0.
            probas = classifier.predict_proba(X_val)
            full = np.zeros((probas.shape[0], ncolumns))
            full[:, classifier.classes_] = probas
            proba_everyone[val_index] = full

        pred = np.argmax(proba_everyone, axis=1)
        self.weak_clf_accuracy = float(accuracy_score(y, pred))
        self.weak_clf_f1_macro = float(f1_score(y, pred, average="macro", zero_division=0))
        logger.info(
            f"Classificador fraco (LR) | "
            f"Acurácia: {self.weak_clf_accuracy:.4f} | "
            f"F1-macro: {self.weak_clf_f1_macro:.4f}"
        )

        y_proba_of_pred = proba_everyone[np.arange(nrows), pred]

        self._proba_everyone = copy.copy(proba_everyone)
        self._pred = copy.copy(pred)
        self._y_proba_of_pred = copy.copy(y_proba_of_pred)

        # Removal probability ∝ confidence on the CORRECT instances.
        correct_proba = copy.copy(y_proba_of_pred)
        correct_proba[pred != y] = 0.0
        total = correct_proba.sum()
        if total > 0:
            correct_proba = correct_proba / total
        return correct_proba

    # ------------------------------------------------------------------
    # Objective 2 — noise: removal probability of the instances
    # classified WRONGLY, ∝ inverse of the entropy (low entropy = more
    # confident in the error = more likely to be noise).
    # ------------------------------------------------------------------
    def identify_noise_by_lower_entropy(self, X):
        wrong_idx = self.y_ != self._pred
        nwrong = int(np.sum(wrong_idx))
        if nwrong == 0:
            logger.info("Sem erros do classificador fraco: nada a remover por ruído.")
            return np.array([], dtype=int)

        entropy = np.array(
            [stats.entropy(p) for p in self._proba_everyone[wrong_idx]]
        )
        span = entropy.max() - entropy.min()
        if span > 0:
            entropy = (entropy - entropy.min()) / span
            entropy = 1.0 - entropy  # invert: low entropy -> high prob.
        else:
            entropy = np.ones_like(entropy)  # equal entropies -> uniform distribution

        s = entropy.sum()
        entropy = entropy / s if s > 0 else np.ones_like(entropy) / len(entropy)

        proba_to_remove = np.zeros(X.shape[0])
        proba_to_remove[wrong_idx] = entropy

        ntoremove = min(int(self.theta * nwrong), int(np.count_nonzero(proba_to_remove)))
        if ntoremove <= 0:
            return np.array([], dtype=int)

        return self._rng.choice(
            a=X.shape[0], size=ntoremove, replace=False, p=proba_to_remove
        )

    def select_end(self, alpha):
        n = len(alpha)
        n_remove = min(int(n * self.beta), int(np.count_nonzero(alpha)))
        if n_remove <= 0:
            return np.array([], dtype=int)
        return self._rng.choice(a=n, size=n_remove, replace=False, p=alpha)

    # ------------------------------------------------------------------
    def select_data(self, X, y):
        X, y = check_X_y(X, y, accept_sparse="csr")

        len_original = len(y)
        self.mask = np.ones(y.size, dtype=bool)
        self.classes_ = np.unique(y)
        self.y_ = y

        # Guard: no class variation or not enough samples for CV.
        _, counts = np.unique(y, return_counts=True)
        if len(self.classes_) < 2 or counts.min() < 2:
            logger.warning(
                "Classes insuficientes para validação cruzada — nenhuma "
                "instância removida pela seleção."
            )
            self.sample_indices_ = np.arange(len_original)
            self.reduction_ = 0.0
            return X, y

        # Objective 1: redundancy.
        alpha = self.fitting_alpha(X, y)
        self._idx_redundant = self.select_end(alpha)
        self.mask[self._idx_redundant] = False

        # Objective 2: noise.
        self._idx_noise = self.identify_noise_by_lower_entropy(X)
        self.mask[self._idx_noise] = False

        self.sample_indices_ = np.arange(len_original)[self.mask]
        self.reduction_ = 1.0 - float(self.mask.sum()) / len_original

        logger.info(
            f"biO-IS | redundantes: {len(self._idx_redundant)} | "
            f"ruidosas: {len(self._idx_noise)} | redução: {self.reduction_:.2%}"
        )
        return X[self.mask], y[self.mask]

    # ------------------------------------------------------------------
    def _safe_n_splits(self, y):
        """Reduces n_splits if the minority class has fewer samples."""
        _, counts = np.unique(y, return_counts=True)
        min_class = int(counts.min())
        n_splits = max(2, min(self.n_splits, min_class))
        if n_splits != self.n_splits:
            logger.warning(
                f"n_splits reduzido de {self.n_splits} para {n_splits} "
                f"(classe minoritária com {min_class} amostras)."
            )
        return n_splits
