"""
Job Process - Runs a heavy job (e.g., fine-tuning) in a process separate from the API
"""

import asyncio
import multiprocessing as mp
import os
import signal
import subprocess
import sys
from typing import Any, AsyncIterator, Callable, Tuple

from loguru import logger


def _run_in_child(target: Callable[..., Any], conn, args: tuple) -> None:
    """Child process entry point: runs the job and sends progress/result back through the pipe"""
    if hasattr(os, "setsid"):
        os.setsid()  # Own group: the kill also reaches the processes created by the job

    from src.api.core.config import setup_logger
    setup_logger()

    try:
        result = target(lambda **progress: conn.send(("progress", progress)), *args)
        conn.send(("result", result))
    except BaseException as e:
        logger.exception(f"Erro no processo do job: {e}")
        conn.send(("error", f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


class JobProcess:
    """
    Runs a function in a child process, outside the API event loop
    Responsibilities: start the process, relay its messages and kill it along with its children
    """

    def __init__(self, target: Callable[..., Any], *args: Any):
        """
        Args:
            target: module-level function (picklable) called as target(report, *args);
                report(**progress) sends progress to the API
        """
        ctx = mp.get_context("spawn")
        self._conn, self._child_conn = ctx.Pipe(duplex=False)
        self._process = ctx.Process(target=_run_in_child, args=(target, self._child_conn, args))

    def start(self) -> None:
        self._process.start()
        self._child_conn.close()  # Only the child writes; without this, recv does not detect the end of the process

    async def messages(self) -> AsyncIterator[Tuple[str, Any]]:
        """Job messages: ("progress", dict) during the run and ("result", value) at the end"""
        while True:
            try:
                kind, payload = await asyncio.to_thread(self._conn.recv)
            except EOFError:
                await asyncio.to_thread(self._process.join)
                raise RuntimeError(f"Processo do job encerrou sem resultado (exit code {self._process.exitcode})")

            if kind == "error":
                raise RuntimeError(payload)
            yield kind, payload
            if kind == "result":
                return

    async def kill(self) -> None:
        """Kills the process and its children (e.g., cross-validation folds), freeing the GPU"""
        pid = self._process.pid
        if pid is None:
            return

        if sys.platform == "win32":
            if self._process.is_alive():
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                self._process.kill()  # Group not created yet (nor children)

        await asyncio.to_thread(self._process.join)
        logger.info(f"Processo do job {pid} encerrado")
