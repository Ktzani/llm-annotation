"""
Base interface of the class filter (Phase 1).

Any pluggable classifier implements this contract. The default implementation
is `LogisticRegressionClassFilter`; new methods (SVM, embeddings, etc.) can be
registered in the factory without changing the rest of the pipeline.
"""
from abc import ABC, abstractmethod
from typing import List

import numpy as np


class ClassFilterBase(ABC):
    """
    Minimal contract of a class filter.

    Conventions:
    - `fit` must be called ONLY with the training data (fit part). Never with
      the held-out chunk that will be predicted — that would leak the experiment.
    - `classes_` is the list of canonical labels (ints) seen in training, in the
      same order as the columns of `predict_proba`.
    """

    @abstractmethod
    def fit(self, texts: List[str], labels: List[int]) -> "ClassFilterBase":
        """Trains the vectorizer + classifier on the training data."""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Returns the probability matrix (n_texts x n_classes), with the columns
        aligned to `self.classes_`.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def classes_(self) -> List[int]:
        """Canonical labels (ints) in the order of the `predict_proba` columns."""
        raise NotImplementedError

    def topk(self, texts: List[str], k: int) -> List[List[int]]:
        """
        Derives the top-k candidate classes per text from `predict_proba`.

        Candidates are returned in ASCENDING CANONICAL ORDER (not in probability
        order) — the presentation to the LLM must not reveal the classifier's
        ranking. The top-k cut uses the probability; the final ordering does not.
        """
        proba = self.predict_proba(texts)
        classes = np.asarray(self.classes_)
        k_eff = min(k, len(classes))

        candidates: List[List[int]] = []
        for row in proba:
            # indices of the k highest probabilities (stable tie-break by order)
            top_idx = np.argsort(row)[::-1][:k_eff]
            labels = sorted(int(classes[i]) for i in top_idx)  # canonical order
            candidates.append(labels)
        return candidates
