"""
Class filter by Logistic Regression over TF-IDF.

First implementation of `ClassFilterBase`. Vectorizer and classifier are
`fit` only on the training set (fit part); the held-out is `transform`ed,
never `fit_transform`ed — avoids leaking the held-out vocabulary.
"""
from typing import List

import numpy as np
from loguru import logger
from sklearn.linear_model import LogisticRegression

from src.utils.text_vectorizer import TextVectorizer
from src.systems.class_filter_system.classifiers.base import ClassFilterBase


class LogisticRegressionClassFilter(ClassFilterBase):
    """
    TF-IDF + LogisticRegression, reusing the shared `TextVectorizer`
    (same TF-IDF parameters as the rest of the repo).

    Uses `fit` on the fit part and `transform` on the held-out (not `fit_transform`),
    so that the vocabulary/IDF is never learned from the predicted chunk — no
    leakage.
    """

    def __init__(
        self,
        C: float = 1.0,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        random_state: int = 42,
        **tfidf_overrides,
    ):
        self._vectorizer = TextVectorizer(**tfidf_overrides)
        self._clf = LogisticRegression(
            C=C,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, texts: List[str], labels: List[int]) -> "LogisticRegressionClassFilter":
        X = self._vectorizer.fit_transform(texts)
        y = np.asarray(labels)
        self._clf.fit(X, y)
        self._fitted = True
        logger.info(
            f"LogisticRegressionClassFilter treinado: {X.shape[0]} textos x "
            f"{X.shape[1]} termos | {len(self.classes_)} classes"
        )
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Chame fit() antes de predict_proba().")
        X = self._vectorizer.transform(texts)
        return self._clf.predict_proba(X)

    @property
    def classes_(self) -> List[int]:
        if not self._fitted:
            raise RuntimeError("classes_ indisponível antes de fit().")
        return [int(c) for c in self._clf.classes_]
