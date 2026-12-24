"""
Ollama VRAM - Unloads the Ollama models from the GPU before a job that needs all of it
"""

import json
import time
import urllib.error
import urllib.request
from typing import List

from loguru import logger


class OllamaVram:
    """
    Frees the VRAM held by Ollama (keep_alive=0) without bringing down the server
    The next annotation reloads the models on demand
    """

    def __init__(self, base_url: str, timeout: float = 60.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def release(self) -> List[str]:
        """Unloads the loaded models and waits for the VRAM to be freed; [] if Ollama is not up"""
        try:
            loaded = self._loaded()
        except (urllib.error.URLError, OSError):
            return []

        for model in loaded:
            self._request("/api/generate", {"model": model, "keep_alive": 0})

        deadline = time.monotonic() + self._timeout
        while self._loaded() and time.monotonic() < deadline:
            time.sleep(1)

        if loaded:
            logger.info(f"VRAM do Ollama liberada: {', '.join(loaded)}")
        return loaded

    def _loaded(self) -> List[str]:
        return [m["name"] for m in self._request("/api/ps").get("models", [])]

    def _request(self, path: str, payload: dict = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self._base_url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            return json.loads(resp.read() or b"{}")
