"""
Base class for Instance Selection methods.

Adapted from waashk/bio-is (src/main/python/iSel/base.py). The only structural
change is removing the dependency on `sklearn.externals.six` — removed in
modern scikit-learn versions — in favor of `abc` from the standard library.
"""
import warnings
from abc import ABCMeta, abstractmethod

from sklearn.base import BaseEstimator


class InstanceReductionWarning(UserWarning):
    """Warning emitted by instance reduction techniques."""


warnings.simplefilter("always", InstanceReductionWarning)


class InstanceSelectionBase(BaseEstimator, metaclass=ABCMeta):
    @abstractmethod
    def __init__(self):
        ...


class InstanceSelectionMixin(InstanceSelectionBase):
    """Mixin shared by all instance selection/reduction techniques."""

    def select_data(self, X, y):
        """
        Data reduction procedure.

        Parameters
        ----------
        X : feature matrix (e.g. sparse TF-IDF).
        y : label vector.
        """
        raise NotImplementedError

    def fit(self, X, y):
        """Runs instance selection and returns ``self``."""
        self.X = X
        self.y = y
        self.select_data(X, y)
        return self
