import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import Settings
from app.services.factory import NLPServices, build_services

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    load_model_at_startup: bool | None = None,
) -> FastAPI:
    configured = settings or Settings()
    configured.validate()
    should_load = (
        configured.load_model_at_startup
        if load_model_at_startup is None
        else load_model_at_startup
    )
    services = build_services(configured)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if should_load:
            try:
                services.semantic.load_model()
                logger.info("Loaded semantic model %s.", services.semantic.model_version)
            except Exception:
                logger.exception(
                    "Failed to load semantic model %s; semantic endpoints will return 503.",
                    services.semantic.model_version,
                )
        if configured.tfidf_baseline_vectorizer_path:
            try:
                services.tfidf_baseline.load()
                logger.info(
                    "Loaded TF-IDF baseline %s.",
                    services.tfidf_baseline.model_version,
                )
            except (OSError, ValueError, TypeError, ImportError, EOFError):
                logger.exception(
                    "Failed to load configured TF-IDF baseline artifacts."
                )
        yield

    application = FastAPI(
        title="Resume Matcher NLP Service",
        description="Text similarity, technical skill analysis, and labelled-pair evaluation.",
        version="1.0.0",
        lifespan=lifespan,
    )
    if configured.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(configured.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type"],
        )
    application.state.services = services
    application.include_router(router)
    return application


app = create_app()
