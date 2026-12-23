import asyncio
from datetime import datetime
from pathlib import Path
from loguru import logger

from src.api.core.state import annotation_jobs
from src.api.schemas.binary_annotation_experiment.experiment import BinaryAnnotationRequest
from src.systems.llm_annotation_system.pipeline_binary import BinaryAnnotationConfig, BinaryAnnotationPipeline
from src.systems.llm_annotation_system.binary_annotation.binary_llm_annotator import BinaryLLMAnnotator


async def run_binary_annotation_background(
    annotation_id: str,
    config: BinaryAnnotationRequest,
):
    update = lambda **fields: annotation_jobs.update(annotation_id, **fields)
    try:
        update(status="running", started_at=datetime.now(), message="Inicializando pipeline de anotação binária...")

        pipeline_config = BinaryAnnotationConfig(
            experiment_config=config,
        )

        update(progress=0.1, message="Configuração montada. Carregando dados...")

        pipeline = BinaryAnnotationPipeline(pipeline_config)

        update(progress=0.2, message="Pipeline criado. Executando...")

        output_dir, texts, categories, ground_truth = await pipeline.run(run_type="dataset")

        update(
            status="completed",
            completed_at=datetime.now(),
            progress=1.0,
            message="Anotação binária concluída com sucesso",
            results={
                "num_texts": len(texts),
                "num_classes": len(config.class_prompts),
                "num_models": len(config.models),
                "has_ground_truth": ground_truth is not None,
                "output_dir": str(output_dir),
            },
        )

        logger.success(f"[{annotation_id}] Anotação binária concluída!")

    except asyncio.CancelledError:
        # As chamadas aos modelos já foram interrompidas e o que foi anotado está no checkpoint
        checkpoint = Path(config.results.dir) / config.dataset_name / BinaryLLMAnnotator.RESULTS_SUBDIR / "intermediate.csv"
        logger.warning(f"[{annotation_id}] Anotação binária cancelada")
        update(
            status="cancelled",
            completed_at=datetime.now(),
            results={"checkpoint": str(checkpoint)},
            message="Anotação cancelada. Rodar o mesmo dataset de novo retoma do checkpoint",
        )
        raise

    except Exception as e:
        logger.exception(f"[{annotation_id}] Erro na anotação binária: {e}")
        update(status="failed", completed_at=datetime.now(), message=f"Erro: {str(e)}")
