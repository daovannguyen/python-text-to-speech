"""Offline Windows SAPI5 TTS engine using pyttsx3."""

from __future__ import annotations

import threading
from pathlib import Path

import pyttsx3

from .types import LogCallback, VoiceInfo

try:
    import pythoncom
except ImportError:
    pythoncom = None


def _extract_locale(raw_voice) -> str:
    languages = getattr(raw_voice, "languages", None) or []
    if languages:
        first = languages[0]
        if isinstance(first, bytes):
            first = first.decode("utf-8", errors="ignore")
        cleaned = str(first).strip("\x05").strip()
        if cleaned:
            return cleaned

    voice_id = str(getattr(raw_voice, "id", "")).lower()
    name = str(getattr(raw_voice, "name", "")).lower()
    if "viet" in name or "vi-vn" in voice_id or "vi_vn" in voice_id:
        return "vi-VN"
    if "english" in name or "en-us" in voice_id:
        return "en-US"
    if "en-gb" in voice_id:
        return "en-GB"
    return "Windows"


class SapiTTSEngine:
    """Offline Windows SAPI5 TTS engine (COM-safe for background threads)."""

    engine_id = "sapi"
    display_name = "Windows SAPI5 / pyttsx3 (Offline - Có sẵn trên Windows)"
    chunk_ext = ".wav"
    recommended_chunk_chars = 1500

    def list_voices(self) -> list[VoiceInfo]:
        com_initialized = False
        if pythoncom is not None:
            pythoncom.CoInitialize()
            com_initialized = True

        try:
            engine = pyttsx3.init()
            raw_voices = engine.getProperty("voices") or []
            voices: list[VoiceInfo] = []
            for raw in raw_voices:
                voices.append(
                    VoiceInfo(
                        id=str(raw.id),
                        name=str(getattr(raw, "name", raw.id)),
                        locale=_extract_locale(raw),
                        gender=str(getattr(raw, "gender", "") or ""),
                        engine=self.engine_id,
                    )
                )
            engine.stop()
            del engine
            return voices
        finally:
            if com_initialized and pythoncom is not None:
                pythoncom.CoUninitialize()

    def synthesize_chunk(
        self,
        text: str,
        voice: VoiceInfo,
        speed: float,
        output_path: Path,
        cancel_event: threading.Event | None = None,
        on_log: LogCallback | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Đã hủy bởi người dùng.")

        com_initialized = False
        if pythoncom is not None:
            pythoncom.CoInitialize()
            com_initialized = True

        try:
            engine = pyttsx3.init()
            engine.setProperty("voice", voice.id)
            clamped_speed = max(0.5, min(2.0, speed))
            target_rate = max(60, min(400, int(200 * clamped_speed)))
            engine.setProperty("rate", target_rate)

            engine.save_to_file(text, str(output_path))
            engine.runAndWait()
            engine.stop()
            del engine

            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError("Windows SAPI5 không tạo được file WAV cho chunk này.")
        finally:
            if com_initialized and pythoncom is not None:
                pythoncom.CoUninitialize()
