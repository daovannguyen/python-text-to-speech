"""Shared data types and protocol for TTS engines."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

LogCallback = Callable[[str], None]


@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing a single voice from any TTS engine."""

    id: str
    name: str
    locale: str
    gender: str
    engine: str
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        gender_part = f" - {self.gender}" if self.gender else ""
        return f"[{self.locale}] {self.name}{gender_part}"


class TTSEngine(Protocol):
    """Protocol implemented by all TTS engine backends."""

    engine_id: str
    display_name: str
    chunk_ext: str
    recommended_chunk_chars: int

    def list_voices(self) -> list[VoiceInfo]:
        """Return available voices for this engine."""
        ...

    def synthesize_chunk(
        self,
        text: str,
        voice: VoiceInfo,
        speed: float,
        output_path: Path,
        cancel_event: threading.Event | None = None,
        on_log: LogCallback | None = None,
    ) -> None:
        """Synthesize a single text chunk to output_path."""
        ...
