import asyncio
from datetime import datetime
from typing import Callable

from loguru import logger

from src.api.core.job_process import JobProcess
from src.api.core.state import fine_tuning_jobs
from src.api.schemas.fine_tuning.fine_tuning import FineTuningRequest
from src.systems.fine_tune_system.pipeline import FineTuningConfig, FineTuningPipeline


def run_fine_tuning_job(report: Callable[..., None], config: FineTuningRequest) -> dict:
    """Runs the fine-tuning in the separate process; report sends the progress to the API"""
    # The API passes the already validated request (in-memory form of FineTuningConfig).
    ft_config = FineTuningConfig(experiment_config=config)
    pipeline = FineTuningPipeline(ft_config)
    report(run_name=pipeline.fine_tune_output_dir.name, output_dir=str(pipeline.fine_tune_output_dir))

    return pipeline.run(run_type=config.run_type, max_parallel_folds=config.max_parallel_folds)


async def run_fine_tuning_background(
    job_id: str,
    config: FineTuningRequest,
) -> None:
    # Separate process: training does not block the worker and cancellation kills the process (frees the GPU)
    update = lambda **fields: fine_tuning_jobs.update(job_id, **fields)
    process = JobProcess(run_fine_tuning_job, config)
    run_info: dict = {}
    results: dict = {}

    try:
        update(status="running", started_at=datetime.now(), message="Inicializando pipeline de fine-tuning...")

        logger.info(
            f"[{job_id}] Iniciando fine-tuning — dataset={config.dataset.dataset_name}, "
            f"model={config.model_name}, instance_selection={config.instance_selection.enabled} "
            f"({config.instance_selection.method})"
        )

        process.start()

        update(progress=0.1, message="Processo de fine-tuning iniciado. Carregando dados...")

        async for kind, payload in process.messages():
            if kind == "progress":
                run_info = payload
                update(
                    progress=0.2,
                    message=f"Pipeline criado ({run_info['run_name']}). Executando run_type='{config.run_type}'...",
                )
            else:
                results = payload

        update(
            status="completed",
            completed_at=datetime.now(),
            progress=1.0,
            message="Fine-tuning concluído com sucesso",
            results={
                "dataset_name": config.dataset.dataset_name,
                "run_name": run_info.get("run_name"),
                "output_dir": run_info.get("output_dir"),
                "model_name": config.model_name,
                "run_type": config.run_type,
                "max_parallel_folds": config.max_parallel_folds,
                "instance_selection": config.instance_selection.model_dump(),
                "metrics": results,
            },
        )

        logger.success(f"[{job_id}] Fine-tuning concluído!")

    except asyncio.CancelledError:
        await process.kill()
        logger.warning(f"[{job_id}] Fine-tuning cancelado")
        message = "Fine-tuning cancelado"
        if run_info:
            message += f" (arquivos parciais em {run_info['output_dir']}; para retomar: resume_from='{run_info['run_name']}')"
        update(status="cancelled", completed_at=datetime.now(), message=message)
        raise

    except Exception as e:
        await process.kill()
        logger.exception(f"[{job_id}] Erro no fine-tuning: {e}")
        update(status="failed", completed_at=datetime.now(), message=f"Erro: {str(e)}")
