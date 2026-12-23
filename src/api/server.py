import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from redis.exceptions import ConnectionError as RedisConnectionError

from src.api.core.config import setup_logger, setup_cors
from src.api.routes.annotation import router as annotation_router
from src.api.routes.binary_annotation import router as binary_annotation_router
from src.api.routes.datasets import router as datasets_router
from src.api.routes.health import router as health_router
from src.api.routes.fine_tuning import router as fine_tuning_router
from src.api.routes.consensus import router as consensus_router
from src.api.routes.queue import router as queue_router

setup_logger()

app = FastAPI(
    title="LLM Annotation API",
    description="API para experimentação de anotação com múltiplos LLMs e fine-tuning",
    version="1.0.0",
)

setup_cors(app)

app.include_router(annotation_router)
app.include_router(binary_annotation_router)
app.include_router(consensus_router)
app.include_router(fine_tuning_router)
app.include_router(queue_router)
app.include_router(datasets_router)
app.include_router(health_router)


@app.exception_handler(RedisConnectionError)
async def redis_unavailable(request: Request, exc: RedisConnectionError):
    """Fila e status dos jobs dependem do Redis"""
    return JSONResponse(status_code=503, content={"detail": f"Redis indisponível (suba o redis-server): {exc}"})


@app.get("/")
async def root():
    """Endpoint raiz"""
    return {
        "message": "LLM Annotation API",
        "version": "1.0.0",
        "endpoints": {
            "POST /annotation": "Enfileirar nova anotação",
            "GET /annotation/{annotation_id}": "Obter status da anotação",
            "GET /annotation": "Listar todas as anotações",
            "POST /annotation/{annotation_id}/cancel": "Cancelar anotação (na fila ou em execução)",
            "POST /binary-annotation": "Enfileirar anotação binária (sim/não por classe); status e cancelamento pelas rotas /annotation",
            "POST /binary-annotation/consensus": "Aplicar consenso sobre uma anotação binária; status pela rota /consensus",
            "POST /fine-tuning": "Enfileirar job de fine-tuning",
            "GET /fine-tuning/{job_id}": "Obter status do job de fine-tuning",
            "POST /fine-tuning/{job_id}/cancel": "Cancelar job de fine-tuning (na fila ou em execução)",
            "GET /fine-tuning": "Listar todos os jobs de fine-tuning",
            "GET /queue": "Job em execução, fila e estado do worker",
            "POST /consensus": "Aplicar consenso sobre as anotações de um experimento",
            "GET /consensus/{job_id}": "Obter status do job de consenso",
            "GET /consensus": "Listar todos os jobs de consenso",
            "GET /datasets": "Listar datasets disponíveis",
            "GET /health": "Health check"
        }
    }


def server():
    """
    Ponto de entrada da aplicação
    """
    uvicorn.run(
        "src.api.server:app",  # ajuste o path se o arquivo tiver outro nome
        reload=True,        # útil em desenvolvimento
        log_level="info",
    )


if __name__ == "__main__":
    server()
