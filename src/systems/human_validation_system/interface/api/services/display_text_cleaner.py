"""
Display Text Cleaner - Removes the duplicated description from books texts at display time only
"""
import re

from loguru import logger


class DisplayTextCleaner:
    """
    Cleans the text shown to the evaluator, without changing the data.

    The original `waashk/books` has almost every text as
    "title . lowercase description Original Description", i.e., the same
    description twice. When the second half is identical to the first
    (ignoring case and spaces), it shows only "title . Original Description".
    Any other text is returned unchanged.
    """

    SEPARATOR = " . "
    MIN_LENGTH = 40

    def __init__(self):
        logger.debug("DisplayTextCleaner inicializado")

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    def clean(self, text: str) -> str:
        title, sep, body = text.partition(self.SEPARATOR)
        if not sep or len(body) < 2 * self.MIN_LENGTH:
            return text
        probe = self._norm(body)[: self.MIN_LENGTH]
        lowered = body.lower()
        # Start of the 2nd copy: next occurrence of the beginning of the description
        start = lowered.find(probe[:20], len(probe))
        while start != -1:
            first, second = body[:start], body[start:]
            if self._norm(first) == self._norm(second):
                return f"{title}{sep}{second.strip()}"
            start = lowered.find(probe[:20], start + 1)
        return text
