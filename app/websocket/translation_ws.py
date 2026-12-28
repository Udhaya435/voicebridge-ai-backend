"""WebSocket endpoint: /ws/translation/{meeting_id}/{participant_id}

Protocol:
- Client connects with meeting_id (UUID or meeting_code) and participant_id.
- Backend validates participant membership in PostgreSQL before accepting/processing.
- Client sends:
  - Binary frames: raw little-endian 16-bit mono PCM @ 16kHz (validated for size).
  - JSON text frames:
    - {"type": "audio_chunk", "sequence": 1, "sample_rate": 16000, "data_base64": "..."}
    - {"type": "flush"}  -> force VAD buffer flush (end of speech button / mic mute)
    - {"type": "update_languages", "input_language": "ta", "output_language": "en"}
    - {"type": "ping"}   -> {"type": "pong"}
- Backend sends:
  - JSON status/events:
    - {"type": "connected", ...}
    - {"type": "processing_status", "stage": "listening|stt|translating|synthesizing|idle"}
    - {"type": "source_transcript", "text": "...", "utterance_id": n} (ONLY to speaker)
    - {"type": "translated_audio_meta", ...} + binary WAV frame (ONLY to intended remote recipient)
    - {"type": "translation_delivered", "utterance_id": n, "recipients": k, "latency": {...}} (to speaker)
    - {"type": "error", "stage": "...", "code": "...", "message": "..."}
"""
import asyncio
import base64
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.ai.pipeline import TranslationPipeline
from app.ai.vad import VADUtteranceBuffer
from app.core.config import get_settings
from app.core.security import TranslationPipelineError, VoiceBridgeError
from app.database.session import SessionLocal
from app.services.meeting_service import (
    update_participant_connection_status,
    validate_participant_in_meeting,
)
from app.websocket.manager import ParticipantSocket, audio_router

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/translation/{meeting_id}/{participant_id}")
async def translation_websocket(
    websocket: WebSocket,
    meeting_id: str,
    participant_id: str,
) -> None:
    settings = get_settings()

    # Validate meeting and participant membership against PostgreSQL BEFORE accepting audio
    db = SessionLocal()
    try:
        meeting, participant = validate_participant_in_meeting(
            db=db,
            meeting_identifier=meeting_id,
            participant_id=participant_id,
            allow_rejoin=True,
        )
        canonical_meeting_id = str(meeting.id)
        display_name = participant.display_name
        input_language = participant.input_language
        output_language = participant.output_language
        update_participant_connection_status(db, participant_id, "connected")
    except VoiceBridgeError as exc:
        await websocket.accept()
        await websocket.send_json(
            {"type": "error", "stage": "auth", "code": exc.code, "message": exc.message}
        )
        await websocket.close(code=1008, reason=exc.code)
        return
    except Exception as exc:
        logger.exception("WebSocket validation error: %s", exc)
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "stage": "database",
                "code": "DB_UNAVAILABLE",
                "message": "Database validation failed. Please retry.",
            }
        )
        await websocket.close(code=1011, reason="DB_UNAVAILABLE")
        return
    finally:
        db.close()

    await websocket.accept()

    conn = ParticipantSocket(
        meeting_id=canonical_meeting_id,
        participant_id=participant_id,
        display_name=display_name,
        input_language=input_language,
        output_language=output_language,
        websocket=websocket,
    )
    await audio_router.register(conn)
    await audio_router.broadcast_participant_status(canonical_meeting_id, participant_id, "connected")

    await conn.send_json_safe(
        {
            "type": "connected",
            "meeting_id": canonical_meeting_id,
            "participant_id": participant_id,
            "input_language": conn.input_language,
            "output_language": conn.output_language,
            "privacy_mode": "ai_only_no_raw_audio_passthrough",
        }
    )

    pipeline = TranslationPipeline(settings)
    vad = VADUtteranceBuffer(
        sample_rate=16000,
        energy_threshold=settings.vad_energy_threshold,
        silence_ms=settings.vad_silence_ms,
        max_buffer_seconds=settings.max_audio_buffer_seconds,
    )

    async def process_and_route(wav_bytes: bytes, utterance_id: int) -> None:
        try:
            await conn.send_json_safe(
                {"type": "processing_status", "stage": "stt", "utterance_id": utterance_id}
            )
            result = await pipeline.process_utterance(
                wav_bytes=wav_bytes,
                source_language=conn.input_language,
                target_language=conn.output_language,
                mime_type="audio/wav",
            )

            # Drop stale result if a newer utterance has superseded it
            if utterance_id < conn.latest_utterance_id - 2:
                return

            if result is None:
                await conn.send_json_safe(
                    {"type": "processing_status", "stage": "idle", "utterance_id": utterance_id}
                )
                return

            # Send recognized source text ONLY to the speaker locally
            await conn.send_json_safe(
                {
                    "type": "source_transcript",
                    "utterance_id": utterance_id,
                    "text": result.source_text,
                    "source_language": result.source_language,
                    "target_language": result.target_language,
                    "latency": {
                        "stt_ms": result.latency.stt_ms,
                        "translation_ms": result.latency.translation_ms,
                        "tts_ms": result.latency.tts_ms,
                        "total_ms": result.latency.total_ms,
                    },
                }
            )

            # Route AI-generated audio + translated text ONLY to intended remote recipient(s)
            latency_dict = {
                "stt_ms": result.latency.stt_ms,
                "translation_ms": result.latency.translation_ms,
                "tts_ms": result.latency.tts_ms,
                "total_ms": result.latency.total_ms,
            }
            delivered = await audio_router.route_translated_audio(
                meeting_id=canonical_meeting_id,
                sender_id=participant_id,
                sender_name=display_name,
                utterance_id=utterance_id,
                translated_text=result.translated_text,
                source_language=result.source_language,
                target_language=result.target_language,
                tts_provider=result.tts_provider,
                audio_bytes=result.audio_bytes,
                mime_type=result.mime_type,
                latency=latency_dict,
            )

            await conn.send_json_safe(
                {
                    "type": "translation_delivered",
                    "utterance_id": utterance_id,
                    "recipients": delivered,
                    "tts_provider": result.tts_provider,
                    "latency": latency_dict,
                }
            )
            await conn.send_json_safe(
                {"type": "processing_status", "stage": "idle", "utterance_id": utterance_id}
            )

        except TranslationPipelineError as exc:
            # STRICT PRIVACY: never transmit or fall back to original audio on failure.
            await conn.send_json_safe(
                {
                    "type": "error",
                    "stage": exc.stage,
                    "code": exc.code,
                    "message": exc.message,
                    "utterance_id": utterance_id,
                    "original_audio_blocked": True,
                }
            )
            await conn.send_json_safe(
                {"type": "processing_status", "stage": "idle", "utterance_id": utterance_id}
            )
        except asyncio.CancelledError:
            logger.debug("Utterance %s cancelled for participant %s", utterance_id, participant_id)
        except Exception as exc:
            logger.exception("Unexpected audio pipeline error: %s", exc)
            await conn.send_json_safe(
                {
                    "type": "error",
                    "stage": "pipeline",
                    "code": "PIPELINE_ERROR",
                    "message": "Translation failed unexpectedly. Original audio was blocked for privacy.",
                    "utterance_id": utterance_id,
                    "original_audio_blocked": True,
                }
            )
            await conn.send_json_safe(
                {"type": "processing_status", "stage": "idle", "utterance_id": utterance_id}
            )

    def schedule_utterance(wav_bytes: bytes) -> None:
        conn.latest_utterance_id += 1
        uid = conn.latest_utterance_id
        # Cancel outdated still-running task if queue grows behind real-time
        if conn.active_task and not conn.active_task.done():
            conn.active_task.cancel()
        conn.active_task = asyncio.create_task(process_and_route(wav_bytes, uid))

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                chunk = message["bytes"]
                if len(chunk) > settings.max_audio_payload_bytes:
                    await conn.send_json_safe(
                        {
                            "type": "error",
                            "stage": "validation",
                            "code": "PAYLOAD_TOO_LARGE",
                            "message": "Audio chunk exceeded maximum allowed size.",
                        }
                    )
                    continue
                wav_bytes = vad.push(chunk)
                if wav_bytes:
                    schedule_utterance(wav_bytes)

            elif "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    await conn.send_json_safe(
                        {
                            "type": "error",
                            "stage": "validation",
                            "code": "INVALID_JSON",
                            "message": "Malformed WebSocket message.",
                        }
                    )
                    continue

                msg_type = data.get("type")

                if msg_type == "ping":
                    await conn.send_json_safe({"type": "pong"})
                elif msg_type == "flush":
                    wav_bytes = vad.flush()
                    if wav_bytes:
                        schedule_utterance(wav_bytes)
                elif msg_type == "update_languages":
                    new_in = data.get("input_language")
                    new_out = data.get("output_language")
                    valid_pairs = {
                        ("ta", "en"),
                        ("tanglish", "en"),
                        ("hi", "en"),
                        ("te", "en"),
                        ("ml", "en"),
                        ("kn", "en"),
                        ("en", "ta"),
                        ("en", "hi"),
                        ("en", "te"),
                        ("en", "ml"),
                        ("en", "kn"),
                    }
                    if (new_in, new_out) in valid_pairs:
                        conn.input_language = new_in
                        conn.output_language = new_out
                        await conn.send_json_safe(
                            {
                                "type": "languages_updated",
                                "input_language": new_in,
                                "output_language": new_out,
                            }
                        )
                    else:
                        await conn.send_json_safe(
                            {
                                "type": "error",
                                "stage": "validation",
                                "code": "UNSUPPORTED_LANGUAGE_PAIR",
                                "message": f"Unsupported language direction: {new_in} -> {new_out}.",
                            }
                        )
                elif msg_type == "audio_chunk":
                    seq = data.get("sequence")
                    if isinstance(seq, int):
                        if seq in conn.seen_sequences:
                            continue  # Duplicate chunk prevention
                        conn.seen_sequences.add(seq)
                        if len(conn.seen_sequences) > 5000:
                            conn.seen_sequences.clear()

                    b64_audio = data.get("data_base64")
                    if not isinstance(b64_audio, str):
                        continue
                    try:
                        chunk = base64.b64decode(b64_audio, validate=True)
                    except Exception:
                        await conn.send_json_safe(
                            {
                                "type": "error",
                                "stage": "validation",
                                "code": "INVALID_AUDIO_ENCODING",
                                "message": "Invalid base64 audio payload.",
                            }
                        )
                        continue
                    if len(chunk) > settings.max_audio_payload_bytes:
                        await conn.send_json_safe(
                            {
                                "type": "error",
                                "stage": "validation",
                                "code": "PAYLOAD_TOO_LARGE",
                                "message": "Audio chunk exceeded maximum allowed size.",
                            }
                        )
                        continue
                    wav_bytes = vad.push(chunk)
                    if wav_bytes:
                        schedule_utterance(wav_bytes)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.exception("WebSocket loop error for %s: %s", participant_id, exc)
    finally:
        await audio_router.unregister(canonical_meeting_id, participant_id, websocket)
        await audio_router.broadcast_participant_status(
            canonical_meeting_id, participant_id, "disconnected"
        )
        db = SessionLocal()
        try:
            update_participant_connection_status(db, participant_id, "disconnected")
        except Exception:
            pass
        finally:
            db.close()
