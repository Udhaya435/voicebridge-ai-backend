import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.health import router as health_router
from app.api.meetings import router as meetings_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.security import VoiceBridgeError
from app.websocket.translation_ws import router as ws_router

settings = get_settings()
configure_logging(debug=settings.debug)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Real-time two-way AI voice translation meeting platform "
            "(Tamil/Tanglish <-> English). Original microphone audio is never transmitted directly."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(VoiceBridgeError)
    async def voicebridge_exception_handler(_request: Request, exc: VoiceBridgeError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected server error occurred.",
            },
        )

    app.include_router(health_router)
    app.include_router(meetings_router)
    app.include_router(ws_router)

    @app.get("/")
    def root():
        return {
            "service": settings.app_name,
            "status": "running",
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
