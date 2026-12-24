"""
Human validation web interface server (FastAPI API + screens from `interface/web`).

Screens: /        login
         /avaliar evaluation (evaluator)
         /admin   monitoring and control of the rounds (administrator)

Deploy (Docker / server):
    uvicorn src.systems.human_validation_system.interface.api.server:create_app_from_env --factory
with the HV_* variables from .env (see docs/HUMAN_VALIDATION.md).
"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.config.human_validation import AUTO_CLOSE_CHECK_SECONDS
from src.systems.human_validation_system.interface.api.core.settings import InterfaceSettings
from src.systems.human_validation_system.interface.api.routes.admin import router as admin_router
from src.systems.human_validation_system.interface.api.routes.auth import router as auth_router
from src.systems.human_validation_system.interface.api.routes.evaluator import router as evaluator_router
from src.systems.human_validation_system.interface.api.services.auto_close_scheduler import AutoCloseScheduler
from src.systems.human_validation_system.interface.api.services.response_store import ResponseStore
from src.systems.human_validation_system.interface.api.services.round_controller import RoundController

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
PAGES = {"/": "index.html", "/avaliar": "avaliar.html", "/admin": "admin.html"}


def web_version() -> str:
    """Screen version (last modification in web/): open tabs notice updates."""
    return str(int(max(p.stat().st_mtime for p in WEB_DIR.rglob("*") if p.is_file())))


def create_app(settings: InterfaceSettings) -> FastAPI:
    store = ResponseStore(settings.db_path)
    controller = RoundController(settings, store)
    scheduler = AutoCloseScheduler(controller, AUTO_CLOSE_CHECK_SECONDS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Automatic closing at the end of the review window (respects the on/off switch on the screen)
        task = asyncio.create_task(scheduler.run())
        yield
        task.cancel()

    app = FastAPI(title="Validação Humana", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.controller = controller

    @app.middleware("http")
    async def no_cache_screens(request, call_next):
        # Screens/JS/CSS always revalidated: changes show up with an F5
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.include_router(auth_router)
    app.include_router(evaluator_router)
    app.include_router(admin_router)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    def render(page: str) -> HTMLResponse:
        # CSS/JS with ?v=<version>: the browser never mixes old (cached) files with new screens
        html = (WEB_DIR / page).read_text(encoding="utf-8").replace("__VERSAO__", web_version())
        return HTMLResponse(html)

    for route, page in PAGES.items():
        app.add_api_route(route, lambda page=page: render(page), include_in_schema=False)

    @app.get("/api/versao", include_in_schema=False)
    def version():
        return {"versao": web_version()}

    @app.get("/api/saude", include_in_schema=False)
    def health():
        return {"status": "ok"}

    return app


def create_app_from_env() -> FastAPI:
    """Factory for `uvicorn --factory`: reads HV_* from the environment/.env."""
    load_dotenv()
    settings = InterfaceSettings.from_env()
    if not settings.experiments:
        raise RuntimeError("Nenhum experimento configurado (ex.: HV_EXPERIMENT_BOOKS=2026-09-13_07-19-54)")
    return create_app(settings)
