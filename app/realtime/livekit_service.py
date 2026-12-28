"""LiveKit Open Source token generation and room utilities.

CRITICAL AUDIO PRIVACY ENFORCEMENT:
Participant LiveKit tokens are explicitly scoped with `can_publish_sources`
restricted to CAMERA and SCREEN_SHARE ONLY. Original microphone audio tracks
(`microphone`) are FORBIDDEN at the LiveKit token/SFU permission layer.
"""
import logging
from datetime import timedelta

from app.core.config import Settings
from app.core.security import VoiceBridgeError

logger = logging.getLogger(__name__)


def create_participant_token(
    settings: Settings,
    room_name: str,
    participant_identity: str,
    display_name: str,
) -> str:
    """Create a secure LiveKit JWT token that permits video/screenshare ONLY (no mic audio)."""
    if not settings.livekit_api_key or not settings.livekit_api_secret:
        raise VoiceBridgeError(
            code="LIVEKIT_NOT_CONFIGURED",
            message="LiveKit API credentials are not configured on the backend.",
            status_code=503,
        )

    try:
        from livekit import api as lk_api

        # Enforce server-side privacy: NEVER grant microphone publish permission.
        grants = lk_api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=False,
            can_publish_sources=[
                "camera",
                "screen_share",
                "screen_share_audio",
            ],
        )

        token = (
            lk_api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
            .with_identity(participant_identity)
            .with_name(display_name)
            .with_ttl(timedelta(hours=4))
            .with_grants(grants)
        )
        return token.to_jwt()
    except ImportError as exc:
        logger.error("livekit-api package is not installed: %s", exc)
        raise VoiceBridgeError(
            code="LIVEKIT_SDK_MISSING",
            message="LiveKit server SDK (livekit-api) is not installed on the backend.",
            status_code=503,
        ) from exc
    except Exception as exc:
        logger.exception("Failed to generate LiveKit token: %s", exc)
        raise VoiceBridgeError(
            code="LIVEKIT_TOKEN_ERROR",
            message="Unable to generate LiveKit room token.",
            status_code=500,
        ) from exc
