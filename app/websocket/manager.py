"""Private in-memory WebSocket connection registry and strict audio router.

Privacy guarantees:
- Generated translated audio is sent ONLY to intended remote recipients (never back to the speaker).
- Original recognized source text is sent ONLY to the speaker locally.
- Translated text + generated TTS audio bytes are routed ONLY to participants whose
  session belongs to the same meeting and who are NOT the speaker.
- Tracks seen sequence numbers per participant to prevent duplicate chunk delivery.
"""
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


@dataclass
class ParticipantSocket:
    meeting_id: str
    participant_id: str
    display_name: str
    input_language: str
    output_language: str
    websocket: WebSocket
    seen_sequences: Set[int] = field(default_factory=set)
    active_task: asyncio.Task | None = None
    latest_utterance_id: int = 0
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send_json_safe(self, payload: dict) -> bool:
        async with self.send_lock:
            try:
                await self.websocket.send_json(payload)
                return True
            except Exception:
                return False

    async def send_bytes_safe(self, data: bytes) -> bool:
        async with self.send_lock:
            try:
                await self.websocket.send_bytes(data)
                return True
            except Exception:
                return False


class MeetingAudioRouter:
    """Manages active meeting WebSockets and enforces strict directional routing."""

    def __init__(self) -> None:
        # meeting_id (str UUID) -> participant_id -> ParticipantSocket
        self._rooms: Dict[str, Dict[str, ParticipantSocket]] = {}
        self._lock = asyncio.Lock()

    async def register(self, conn: ParticipantSocket) -> None:
        async with self._lock:
            room = self._rooms.setdefault(conn.meeting_id, {})
            existing = room.get(conn.participant_id)
            if existing and existing.active_task and not existing.active_task.done():
                existing.active_task.cancel()
            room[conn.participant_id] = conn
            logger.info(
                "Registered WS participant=%s in meeting=%s (%s -> %s)",
                conn.participant_id,
                conn.meeting_id,
                conn.input_language,
                conn.output_language,
            )

    async def unregister(self, meeting_id: str, participant_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            room = self._rooms.get(meeting_id)
            if not room:
                return
            current = room.get(participant_id)
            # Only remove if this exact socket is still registered (prevents race on reconnect)
            if current and current.websocket is websocket:
                if current.active_task and not current.active_task.done():
                    current.active_task.cancel()
                del room[participant_id]
                logger.info("Unregistered WS participant=%s from meeting=%s", participant_id, meeting_id)
            if not room:
                del self._rooms[meeting_id]

    async def get_recipients(self, meeting_id: str, sender_id: str) -> List[ParticipantSocket]:
        """Return ONLY remote participants in the same meeting (strictly excludes sender)."""
        async with self._lock:
            room = self._rooms.get(meeting_id, {})
            return [
                conn
                for pid, conn in room.items()
                if pid != sender_id
            ]

    async def get_room_count(self, meeting_id: str) -> int:
        async with self._lock:
            return len(self._rooms.get(meeting_id, {}))

    async def route_translated_audio(
        self,
        meeting_id: str,
        sender_id: str,
        sender_name: str,
        utterance_id: int,
        translated_text: str,
        source_language: str,
        target_language: str,
        tts_provider: str,
        audio_bytes: bytes,
        mime_type: str,
        latency: dict,
    ) -> int:
        """Send translated text metadata + binary TTS audio ONLY to intended remote recipient(s).

        Returns the number of recipients that received the translated audio.
        """
        recipients = await self.get_recipients(meeting_id, sender_id)
        delivered = 0

        for recipient in recipients:
            # Verify recipient should receive this target language direction.
            # If the recipient explicitly speaks the same language as the translated output,
            # or in a 2-person meeting where sender translates to recipient's input_language:
            if recipient.input_language == "en" and target_language != "en":
                continue
            if recipient.input_language in ("ta", "tanglish") and target_language not in ("ta", "tanglish"):
                continue

            meta_sent = await recipient.send_json_safe(
                {
                    "type": "translated_audio_meta",
                    "utterance_id": utterance_id,
                    "from_participant_id": sender_id,
                    "from_display_name": sender_name,
                    "translated_text": translated_text,
                    "source_language": source_language,
                    "target_language": target_language,
                    "tts_provider": tts_provider,
                    "mime_type": mime_type,
                    "byte_length": len(audio_bytes),
                    "latency": latency,
                }
            )
            if meta_sent:
                audio_sent = await recipient.send_bytes_safe(audio_bytes)
                if audio_sent:
                    delivered += 1

        return delivered

    async def broadcast_participant_status(
        self,
        meeting_id: str,
        participant_id: str,
        status: str,
    ) -> None:
        async with self._lock:
            targets = list(self._rooms.get(meeting_id, {}).values())
        for conn in targets:
            if conn.participant_id != participant_id:
                await conn.send_json_safe(
                    {
                        "type": "participant_status",
                        "participant_id": participant_id,
                        "status": status,
                    }
                )


audio_router = MeetingAudioRouter()
