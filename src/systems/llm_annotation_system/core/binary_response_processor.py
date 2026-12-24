"""
Binary Response Processor - Processes the LLMs' yes/no answers
"""

from typing import Optional
from loguru import logger
import math
import re

from src.systems.llm_annotation_system.core.response_processor import ResponseProcessor


class BinaryResponseProcessor(ResponseProcessor):
    """
    Processes the LLMs' yes/no answers
    Responsibilities: extract the answer (1 = yes, 0 = no, -1 = invalid), its confidence and P(yes)
    """

    YES = ("sim", "yes", "true", "verdadeiro", "s", "y", "1")
    NO = ("não", "nao", "no", "false", "falso", "n", "0")

    # Reasoning: everything up to the last closing tag and any open block without a closing tag (cut off) is left out
    _THINK_CLOSE = re.compile(r"</(?:think|thinking|reasoning)>", re.IGNORECASE)
    _THINK_OPEN = re.compile(r"<(?:think|thinking|reasoning)>.*", re.DOTALL | re.IGNORECASE)
    _UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")

    # Key + separator + value: {"resposta": "SIM"}, Resposta: SIM, **Resposta final:** NAO, a resposta é SIM
    _KEY_VALUE = (
        r"""(?<!\w)[\\"'“”*]*(?:KEYS)(?:[\s_]*final)?[\\"'“”*]*\s*(?::|=|é|is|->|→)"""
        r"""\s*[\\"'“”*]*\s*([^"'“”,;}\]\n\\]*)"""
    )
    _ANSWER_FIELD = re.compile(_KEY_VALUE.replace("KEYS", "resposta|answer|response"), re.IGNORECASE)
    _OTHER_FIELD = re.compile(
        _KEY_VALUE.replace("KEYS", "r[oó]tulo|label|decis[aã]o|veredito|verdict|resultado|result|classifica[cç][aã]o"),
        re.IGNORECASE,
    )
    # No field: only a short, isolated answer at the start ("SIM", "**Não.**", "Sim, ...", "SIM - ...")
    _ALONE = re.compile(r"""^\W*(\w+)[ \t*_`"'“”.!?)\]}]*(?:$|[,;:\n—–-])""")
    _VALUE_TRIM = " \t*_`.!?\"'“”"

    # Whole words searched in the logprobs (single letters would match pieces of other tokens)
    _CONFIDENCE_WORDS = {1: ("yes", "sim", "true"), 0: ("no", "não", "nao", "false")}

    @classmethod
    def parse_answer(cls, response: Optional[str]) -> int:
        """Answer from the answer field (JSON or "Resposta: X") or, without it, a short isolated answer: 1, 0 or -1"""
        if response is None:
            return -1

        text = cls._THINK_CLOSE.split(str(response))[-1]
        text = cls._THINK_OPEN.sub("", text)
        text = cls._UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text).strip()

        label = cls._field_label(text)
        if label is not None:
            return label

        alone = cls._ALONE.match(text)
        return cls._to_label(alone.group(1)) if alone else -1

    @classmethod
    def _field_label(cls, text: str) -> Optional[int]:
        """Label from the answer fields; None when the text has none"""
        labels = [cls._to_label(value) for value in cls._ANSWER_FIELD.findall(text)]
        if not labels:
            # Other keys only count with a yes/no value ("rotulo": "ABORTO" is just an echo of the label)
            labels = [label for label in map(cls._to_label, cls._OTHER_FIELD.findall(text)) if label != -1]
        if not labels:
            return None

        # Different values (e.g. the model repeated the format "SIM ou NAO") are ambiguous
        return labels[0] if len(set(labels)) == 1 else -1

    @classmethod
    def _to_label(cls, token: str) -> int:
        """sim/yes/true → 1, não/no/false → 0, anything else (e.g. "talvez", "N/A") → -1"""
        token = token.strip(cls._VALUE_TRIM).lower()
        if token in cls.YES:
            return 1
        if token in cls.NO:
            return 0
        return -1

    def extract_label_and_confidence(self, response, valid_categories=None):
        content = response.get("content", "")
        label = self.parse_answer(content)
        if label == -1:
            logger.warning(f"Resposta sem sim/não reconhecível: '{str(content)[:50]}'")

        confidence = self._answer_confidence(response.get("logprobs"), label)
        return {"label": label, "confidence": confidence}

    def _answer_confidence(self, logprobs, label: int) -> Optional[float]:
        """Probability of the answer token, ignoring the reasoning (same logic as ResponseProcessor)"""
        if not logprobs or label == -1:
            return None

        words = self._CONFIDENCE_WORDS[label]
        inside_think = False
        try:
            for token_info in logprobs:
                token = token_info["token"].strip().lower()

                if token == "<think>":
                    inside_think = True
                    continue
                if token == "</think>":
                    inside_think = False
                    continue

                if not inside_think and token in words:
                    return math.exp(token_info["logprob"])
        except Exception:
            logger.warning("Logprob da resposta não disponível")

        return None

    @staticmethod
    def p_yes(label: int, confidence: Optional[float]) -> Optional[float]:
        """P(yes) of the answer: the confidence of the yes or the complement of the confidence of the no"""
        if confidence is None or label == -1:
            return None
        return confidence if label == 1 else 1.0 - confidence
