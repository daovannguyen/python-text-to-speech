"""Offline neural ONNX TTS engine powered by piper-tts."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import requests
from piper_tts.config import SynthesisConfig
from piper_tts.voice import PiperVoice

from .types import LogCallback, VoiceInfo

_HF_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

_PRESET_VOICES: list[dict[str, str]] = [
    {
        "id": "vi_VN-vais1000-medium",
        "name": "VAIS1000 Medium (Tiếng Việt)",
        "locale": "vi-VN",
        "gender": "Female",
        "hf_path": "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium",
    },
    {
        "id": "vi_VN-25hours_single-low",
        "name": "25hours Single Low (Tiếng Việt - Nhanh)",
        "locale": "vi-VN",
        "gender": "Female",
        "hf_path": "vi/vi_VN/25hours_single/low/vi_VN-25hours_single-low",
    },
    {
        "id": "en_US-lessac-medium",
        "name": "Lessac Medium (English US)",
        "locale": "en-US",
        "gender": "Female",
        "hf_path": "en/en_US/lessac/medium/en_US-lessac-medium",
    },
    {
        "id": "en_US-ryan-medium",
        "name": "Ryan Medium (English US)",
        "locale": "en-US",
        "gender": "Male",
        "hf_path": "en/en_US/ryan/medium/en_US-ryan-medium",
    },
    {
        "id": "en_GB-alba-medium",
        "name": "Alba Medium (English UK)",
        "locale": "en-GB",
        "gender": "Female",
        "hf_path": "en/en_GB/alba/medium/en_GB-alba-medium",
    },
]


class PiperTTSEngine:
    """Offline neural ONNX TTS engine with auto-download & local caching."""

    engine_id = "piper"
    display_name = "Piper ONNX (Offline - Giọng neural tự nhiên, tải model lần đầu)"
    chunk_ext = ".wav"
    recommended_chunk_chars = 1200

    def __init__(self, models_dir: Path | None = None) -> None:
        if models_dir is None:
            models_dir = Path(__file__).resolve().parents[2] / "models" / "piper"
        self._models_dir = models_dir
        self._loaded_voices: dict[str, PiperVoice] = {}

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def list_voices(self) -> list[VoiceInfo]:
        voices: list[VoiceInfo] = []
        known_ids: set[str] = set()

        for preset in _PRESET_VOICES:
            voice_id = preset["id"]
            known_ids.add(voice_id)
            onnx_path = self._models_dir / f"{voice_id}.onnx"
            status_tag = " [Đã tải]" if onnx_path.exists() else " [Tải tự động]"
            voices.append(
                VoiceInfo(
                    id=voice_id,
                    name=f"{preset['name']}{status_tag}",
                    locale=preset["locale"],
                    gender=preset["gender"],
                    engine=self.engine_id,
                    extra={"hf_path": preset["hf_path"]},
                )
            )

        # Also detect any custom .onnx models placed manually in models/piper/
        if self._models_dir.exists():
            for onnx_file in sorted(self._models_dir.glob("*.onnx")):
                stem = onnx_file.stem
                if stem in known_ids:
                    continue
                config_file = onnx_file.with_suffix(".onnx.json")
                if not config_file.exists():
                    continue
                locale = stem.split("-")[0].replace("_", "-") if "-" in stem else "Local"
                voices.append(
                    VoiceInfo(
                        id=stem,
                        name=f"{stem} [Local]",
                        locale=locale,
                        gender="",
                        engine=self.engine_id,
                    )
                )

        return voices

    def _ensure_model_downloaded(
        self,
        voice: VoiceInfo,
        cancel_event: threading.Event | None = None,
        on_log: LogCallback | None = None,
    ) -> Path:
        self._models_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = self._models_dir / f"{voice.id}.onnx"
        config_path = self._models_dir / f"{voice.id}.onnx.json"

        if onnx_path.exists() and config_path.exists():
            return onnx_path

        hf_path = voice.extra.get("hf_path", "")
        if not hf_path:
            raise FileNotFoundError(
                f"Không tìm thấy model Piper local '{onnx_path}' và không có URL tải."
            )

        files_to_download = [
            (f"{_HF_BASE_URL}/{hf_path}.onnx", onnx_path, "model .onnx"),
            (f"{_HF_BASE_URL}/{hf_path}.onnx.json", config_path, "config .onnx.json"),
        ]

        for url, target_path, label in files_to_download:
            if target_path.exists():
                continue
            if on_log is not None:
                on_log(f"  [Piper] Đang tải {label} cho '{voice.id}' (chỉ tải 1 lần đầu)...")
            self._download_file(url, target_path, cancel_event)

        if on_log is not None:
            on_log(f"  [Piper] Đã tải xong model '{voice.id}' vào {self._models_dir}")
        return onnx_path

    def _download_file(
        self,
        url: str,
        target_path: Path,
        cancel_event: threading.Event | None = None,
    ) -> None:
        temp_path = target_path.with_suffix(target_path.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with temp_path.open("wb") as file_obj:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Đã hủy quá trình tải model Piper.")
                        if chunk:
                            file_obj.write(chunk)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise

    def _get_voice(
        self,
        voice: VoiceInfo,
        cancel_event: threading.Event | None = None,
        on_log: LogCallback | None = None,
    ) -> PiperVoice:
        if voice.id in self._loaded_voices:
            return self._loaded_voices[voice.id]

        onnx_path = self._ensure_model_downloaded(voice, cancel_event=cancel_event, on_log=on_log)
        if on_log is not None:
            on_log(f"  [Piper] Đang nạp model '{voice.id}' vào RAM...")
        loaded = PiperVoice.load(str(onnx_path))
        self._loaded_voices[voice.id] = loaded
        return loaded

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

        piper_voice = self._get_voice(voice, cancel_event=cancel_event, on_log=on_log)
        clamped_speed = max(0.5, min(2.0, speed))
        syn_config = SynthesisConfig(length_scale=1.0 / clamped_speed)

        with wave.open(str(output_path), "wb") as wav_file:
            piper_voice.synthesize_wav(text, wav_file, syn_config=syn_config, set_wav_format=True)

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Piper ONNX không tạo được file WAV cho chunk này.")
