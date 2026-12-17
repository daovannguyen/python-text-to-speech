"""Online neural TTS engine powered by Microsoft Edge (edge-tts)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import edge_tts

from .types import LogCallback, VoiceInfo


def _speed_to_edge_rate(speed: float) -> str:
    """Convert multiplier speed (e.g. 1.25) to edge-tts rate string (e.g. '+25%')."""
    clamped = max(0.5, min(2.0, speed))
    percent = round((clamped - 1.0) * 100)
    return f"{percent:+d}%"


def _locale_priority(locale: str) -> tuple[int, str]:
    lower = locale.lower()
    if lower.startswith("vi-"):
        return (0, lower)
    if lower == "en-us":
        return (1, lower)
    if lower == "en-gb":
        return (2, lower)
    if lower.startswith("en-"):
        return (3, lower)
    return (4, lower)


class EdgeTTSEngine:
    """Microsoft Edge Neural TTS engine with retry/backoff for long texts."""

    engine_id = "edge"
    display_name = "Edge-TTS (Online - Giọng tự nhiên, xuất thẳng MP3)"
    chunk_ext = ".mp3"
    recommended_chunk_chars = 2500

    def __init__(self, max_retries: int = 3) -> None:
        self._max_retries = max_retries
        self._cached_voices: list[VoiceInfo] = []

    def list_voices(self) -> list[VoiceInfo]:
        if self._cached_voices:
            return list(self._cached_voices)

        raw_voices = asyncio.run(edge_tts.list_voices())
        voices: list[VoiceInfo] = []
        for item in raw_voices:
            short_name = item.get("ShortName", "")
            friendly_name = item.get("FriendlyName", short_name)
            locale = item.get("Locale", "unknown")
            gender = item.get("Gender", "")
            # Shorten verbose "Microsoft HoaiMy Online (Natural) - Vietnamese (Vietnam)"
            clean_name = friendly_name.replace("Microsoft ", "").replace(" Online (Natural)", "")
            voices.append(
                VoiceInfo(
                    id=short_name,
                    name=clean_name,
                    locale=locale,
                    gender=gender,
                    engine=self.engine_id,
                )
            )

        voices.sort(key=lambda v: (_locale_priority(v.locale), v.name.lower()))
        self._cached_voices = voices
        return list(voices)

    def synthesize_chunk(
        self,
        text: str,
        voice: VoiceInfo,
        speed: float,
        output_path: Path,
        cancel_event: threading.Event | None = None,
        on_log: LogCallback | None = None,
    ) -> None:
        rate_str = _speed_to_edge_rate(speed)
        last_error: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Đã hủy bởi người dùng.")

            try:
                asyncio.run(self._save_async(text, voice.id, rate_str, output_path))
                if output_path.exists() and output_path.stat().st_size > 0:
                    return
                raise RuntimeError("File âm thanh chunk rỗng từ Edge-TTS.")
            except InterruptedError:
                raise
            except Exception as exc:
                last_error = exc
                if attempt < self._max_retries:
                    wait_seconds = 2 ** attempt
                    if on_log is not None:
                        on_log(
                            f"  [Edge-TTS] Lỗi chunk (lần {attempt}/{self._max_retries}): {exc}. "
                            f"Thử lại sau {wait_seconds}s..."
                        )
                    for _ in range(wait_seconds * 10):
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Đã hủy bởi người dùng.")
                        time.sleep(0.1)

        raise RuntimeError(f"Edge-TTS thất bại sau {self._max_retries} lần thử: {last_error}")

    async def _save_async(self, text: str, voice_id: str, rate: str, output_path: Path) -> None:
        communicate = edge_tts.Communicate(text=text, voice=voice_id, rate=rate)
        await communicate.save(str(output_path))
