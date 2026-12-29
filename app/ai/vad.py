"""Voice Activity Detection (VAD) and in-memory PCM16/WAV utilities.

All audio stays strictly in memory. Raw microphone recordings are never written to disk.
Uses NumPy vectorized RMS when available so VAD adds near-zero CPU overhead.
"""
import io
import math
import struct
import wave
from dataclasses import dataclass, field
from typing import Optional

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False


def pcm16_rms_energy(pcm_bytes: bytes) -> float:
    """Compute normalized RMS energy [0.0, 1.0] for little-endian 16-bit signed PCM."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if _HAS_NUMPY:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16, count=usable // 2)
        if samples.size == 0:
            return 0.0
        mean_sq = float(np.mean(samples.astype(np.float32) ** 2))
        return math.sqrt(mean_sq) / 32768.0
    sample_count = usable // 2
    samples = struct.unpack(f"<{sample_count}h", pcm_bytes[:usable])
    mean_sq = sum(s * s for s in samples) / sample_count
    return math.sqrt(mean_sq) / 32768.0


def pcm16_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM16 bytes in an in-memory WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass
class VADUtteranceBuffer:
    """Accumulates short PCM16 chunks and emits complete utterances on silence or max duration."""

    sample_rate: int = 16000
    energy_threshold: float = 0.022
    silence_ms: int = 850
    max_buffer_seconds: int = 6
    min_utterance_ms: int = 500

    _buffer: bytearray = field(default_factory=bytearray)
    _is_speaking: bool = False
    _silence_accum_ms: float = 0.0
    _speech_accum_ms: float = 0.0

    @property
    def bytes_per_ms(self) -> float:
        return (self.sample_rate * 2) / 1000.0

    @property
    def max_bytes(self) -> int:
        return int(self.sample_rate * 2 * self.max_buffer_seconds)

    def reset(self) -> None:
        self._buffer.clear()
        self._is_speaking = False
        self._silence_accum_ms = 0.0
        self._speech_accum_ms = 0.0

    def push(self, pcm_bytes: bytes) -> Optional[bytes]:
        """Push a PCM16 chunk. Returns WAV bytes when an utterance completes, else None."""
        if not pcm_bytes:
            return None

        if len(pcm_bytes) % 2 != 0:
            pcm_bytes = pcm_bytes[:-1]
        if not pcm_bytes:
            return None

        chunk_ms = len(pcm_bytes) / self.bytes_per_ms
        energy = pcm16_rms_energy(pcm_bytes)
        is_voice = energy >= self.energy_threshold

        if is_voice:
            self._is_speaking = True
            self._silence_accum_ms = 0.0
            self._speech_accum_ms += chunk_ms
            self._buffer.extend(pcm_bytes)
        elif self._is_speaking:
            self._silence_accum_ms += chunk_ms
            self._buffer.extend(pcm_bytes)

        if self._is_speaking and len(self._buffer) >= self.max_bytes:
            return self.flush()

        if self._is_speaking and self._silence_accum_ms >= self.silence_ms:
            return self.flush()

        return None

    def flush(self) -> Optional[bytes]:
        """Flush buffered audio as WAV if it meets minimum speech duration."""
        if not self._buffer or self._speech_accum_ms < self.min_utterance_ms:
            self.reset()
            return None
        wav_bytes = pcm16_to_wav_bytes(bytes(self._buffer), sample_rate=self.sample_rate)
        self.reset()
        return wav_bytes

    def flush_with_meta(self) -> Optional[tuple[bytes, float]]:
        """Flush buffered audio and return (wav_bytes, speech_duration_ms)."""
        if not self._buffer or self._speech_accum_ms < self.min_utterance_ms:
            self.reset()
            return None
        capture_ms = round(self._speech_accum_ms, 1)
        wav_bytes = pcm16_to_wav_bytes(bytes(self._buffer), sample_rate=self.sample_rate)
        self.reset()
        return wav_bytes, capture_ms
