import hashlib
import json
from pathlib import Path

import pandas as pd
from transformers import TrainingArguments, set_seed
from datasets import Dataset

from src.systems.fine_tune_system.core.tokenizer import Tokenizer
from src.systems.fine_tune_system.core.model_factory import ModelFactory

from src.systems.fine_tune_system.training.trainer_builder import TrainerBuilder
from src.systems.fine_tune_system.training.metrics import MetricsComputer
from src.systems.fine_tune_system.training.calibration import PREDICTIONS_FILE, softmax
from src.systems.fine_tune_system.training.checkpoint_resume import CheckpointResume
from src.systems.fine_tune_system.training.label_schema import LabelSchema

from src.systems.fine_tune_system.fine_tune.fine_tuner import FineTuner

class SupervisedFineTuner(FineTuner):
    """
    Treina e avalia um fold
    Responsabilidades: treinar pelas épocas configuradas, salvar os pesos finais, o log de treino e os alvos de treino, e depois predizer o conjunto de teste
    """

    FINAL_MODEL_DIR = "final_model"
    TRAINER_STATE_FILE = "trainer_state.json"
    TRAIN_TARGETS_FILE = "train_targets.csv"
    INIT_HEAD_FILE = "init_head_sha256.txt"

    def __init__(
        self,
        model_name: str,
        training_args: TrainingArguments,
        label_schema: LabelSchema,
        tokenizer: Tokenizer,
        model_factory: ModelFactory,
        trainer_builder: TrainerBuilder,
        metrics_computer: MetricsComputer,
    ):
        self.model_name = model_name
        self.training_args = training_args
        self.label_schema = label_schema
        self.tokenizer = tokenizer
        self.model_factory = model_factory
        self.trainer_builder = trainer_builder
        self.metrics_computer = metrics_computer

        self._trainer = None
        self._init_head_sha = None

    @property
    def output_dir(self) -> Path:
        return Path(self.training_args.output_dir)

    def fit(self, train_ds: Dataset):
        set_seed(self.training_args.seed)  # antes de criar o modelo: a cabeça de classificação depende da semente
        model = self.model_factory(self.model_name, self.label_schema).create()
        self._init_head_sha = self._head_sha(model)
        trainer_builder: TrainerBuilder = self.trainer_builder(self.training_args, self.metrics_computer)
        self._trainer = trainer_builder.build(model=model, train_ds=self.tokenizer.encode(train_ds))

        # Retoma do último checkpoint deste fold se a mesma execução foi interrompida; senão treina do zero
        last_checkpoint = CheckpointResume.last_checkpoint(self.output_dir)
        if last_checkpoint:
            CheckpointResume.allow_local_torch_load()
        self._trainer.train(resume_from_checkpoint=last_checkpoint)
        self._check_final_epoch()

    def run_fold(self, split: dict) -> dict:
        """Treina em split["train"] e avalia em split["test"]"""
        self.fit(split["train"])
        self.save_artifacts(split["train"])
        return self.predict_test(split["test"])

    @staticmethod
    def _head_sha(model) -> str:
        """SHA-256 da cabeça de classificação logo após a inicialização"""
        digest = hashlib.sha256()
        for tensor in model.classifier.state_dict().values():
            digest.update(tensor.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def _check_final_epoch(self) -> None:
        """Confere que o treino chegou ao número de épocas configurado"""
        state = self._trainer.state
        if round(state.epoch) != self.training_args.num_train_epochs or state.best_model_checkpoint is not None:
            raise RuntimeError(f"Modelo não é o da última época: epoch={state.epoch}, best={state.best_model_checkpoint}")

    def predict_test(self, test_ds: Dataset) -> dict:
        """Métricas de teste e logits e probabilidades de todas as classes por registro"""
        output = self._trainer.predict(self.tokenizer.encode(test_ds), metric_key_prefix="eval")
        logits = output.predictions
        probs = softmax(logits)

        predictions = pd.concat([
            pd.DataFrame({"text_id": test_ds["text_id"], "label": test_ds["label"]}),
            pd.DataFrame(probs, columns=[f"prob_{k}" for k in range(probs.shape[1])]),
            pd.DataFrame(logits, columns=[f"logit_{k}" for k in range(logits.shape[1])]),
        ], axis=1)
        predictions.to_csv(self.output_dir / PREDICTIONS_FILE, index=False)
        return {**output.metrics, "epoch": self._trainer.state.epoch}

    def save_artifacts(self, train_ds: Dataset) -> None:
        """Pesos finais, log de treino (trainer_state.json), hash da cabeça inicial e o alvo exato de cada linha de treino"""
        self._trainer.save_model(str(self.output_dir / self.FINAL_MODEL_DIR))
        self._trainer.state.save_to_json(str(self.output_dir / self.TRAINER_STATE_FILE))
        (self.output_dir / self.INIT_HEAD_FILE).write_text(self._init_head_sha, encoding="utf-8")
        targets = pd.DataFrame({"text_id": train_ds["text_id"], "target": [json.dumps(t) for t in train_ds["label"]]})
        targets.to_csv(self.output_dir / self.TRAIN_TARGETS_FILE, index=False)
