from datetime import datetime, timezone

from fastapi import APIRouter

from app.core.config import get_settings
from app.database.session import check_database_connection
from app.schemas.meeting import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    settings = get_settings()
    db_ok = check_database_connection()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        database="connected" if db_ok else "disconnected",
        gemini_configured=settings.is_gemini_configured,
        groq_configured=settings.is_groq_configured,
        english_tts_provider=settings.english_tts_provider,
        tamil_tts_provider=settings.tamil_tts_provider,
        livekit_url=settings.livekit_url,
        timestamp=datetime.now(timezone.utc),
    )
