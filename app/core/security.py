import time
from collections import defaultdict, deque
from typing import Deque, Dict
from fastapi import HTTPException, Request, status


class VoiceBridgeError(Exception):
    """Base application error with a user-safe message and machine code."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class MeetingNotFoundError(VoiceBridgeError):
    def __init__(self, meeting_code: str):
        super().__init__(
            code="MEETING_NOT_FOUND",
            message=f"Meeting '{meeting_code}' was not found. Please verify the meeting ID or link.",
            status_code=404,
        )


class MeetingEndedError(VoiceBridgeError):
    def __init__(self, meeting_code: str):
        super().__init__(
            code="MEETING_ENDED",
            message=f"Meeting '{meeting_code}' has already ended.",
            status_code=410,
        )


class ParticipantValidationError(VoiceBridgeError):
    def __init__(self, message: str = "Invalid participant for this meeting."):
        super().__init__(
            code="INVALID_PARTICIPANT",
            message=message,
            status_code=403,
        )


class TranslationPipelineError(VoiceBridgeError):
    """Raised when STT, translation, or TTS fails. NEVER falls back to original audio."""

    def __init__(self, stage: str, code: str, message: str):
        super().__init__(code=code, message=message, status_code=502)
        self.stage = stage


class SlidingWindowRateLimiter:
    """Lightweight in-memory per-IP rate limiter for REST endpoints."""

    def __init__(self, requests_per_minute: int = 60):
        self.limit = requests_per_minute
        self.window_seconds = 60.0
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = self._hits[client_host]

        while bucket and (now - bucket[0]) > self.window_seconds:
            bucket.popleft()

        if len(bucket) >= self.limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "RATE_LIMIT_EXCEEDED",
                    "message": "Too many requests. Please wait a moment and try again.",
                },
            )
        bucket.append(now)
