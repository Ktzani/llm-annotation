from abc import ABC, abstractmethod

class FineTuner(ABC):

    @abstractmethod
    def fit(self, train_ds: list):
        pass

    @abstractmethod
    def run_fold(self, split: dict) -> dict:
        pass
