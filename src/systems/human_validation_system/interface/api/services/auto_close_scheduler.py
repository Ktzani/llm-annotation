"""
Auto Close Scheduler - Closes the round on its own at the end of the review window
"""
import asyncio

from fastapi.concurrency import run_in_threadpool
from loguru import logger

from src.systems.human_validation_system.interface.api.services.round_controller import RoundController


class AutoCloseScheduler:
    """
    Periodically checks whether any complete round has passed the review window.

    Responsibilities:
    - Every `interval_seconds`, ask the RoundController to close the overdue rounds
      (closing already computes estimates, spreadsheet and opens the next round)
    - Never bring the server down: errors go to the log and checking continues
    """

    def __init__(self, controller: RoundController, interval_seconds: int):
        self.controller = controller
        self.interval_seconds = interval_seconds
        logger.debug(f"AutoCloseScheduler inicializado (a cada {interval_seconds}s)")

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_seconds)
            try:
                closed = await run_in_threadpool(self.controller.close_due_rounds)
                if closed:
                    logger.success(f"Rodadas fechadas automaticamente: {closed}")
            except Exception as e:
                logger.error(f"Falha na verificação de fechamento automático: {e}")
