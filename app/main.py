import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.database import PredictionDatabase
from app.ml.runtime import ModelRuntime, ModelUnavailableError
from app.version import __version__

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    runtime: ModelRuntime | None = None,
    database: PredictionDatabase | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    runtime = runtime or ModelRuntime(settings)
    database = database or PredictionDatabase(settings.database_enabled, settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            database.initialize()
        except Exception:
            logger.exception(
                "Database initialization failed; the API will continue without storage"
            )

        if settings.model_load_on_startup:
            try:
                runtime.load()
            except ModelUnavailableError:
                logger.warning("Model is not ready; see /ready for details")
        yield
        database.close()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Production API for hidden-state-based LLM hallucination detection.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.runtime = runtime
    app.state.database = database
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": __version__,
            "docs": "/docs",
        }

    return app


app = create_app()
