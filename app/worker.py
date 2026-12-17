"""Background QThread workers for voice loading, voice preview, and batch TTS conversion."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .audio_merger import merge_chunks_to_mp3
from .engines.types import TTSEngine, VoiceInfo
from .text_chunker import read_text_file, split_text_chunks


@dataclass(frozen=True)
class BatchJobConfig:
    """Configuration for a batch folder-to-MP3 conversion run."""

    input_root: Path
    output_root: Path
    files: list[Path]
    engine: TTSEngine
    voice: VoiceInfo
    speed: float
    skip_existing: bool
    bitrate: str
    chunk_size_override: int | None = None


class VoiceLoaderWorker(QThread):
    """Loads available voices for a TTS engine off the UI thread."""

    voices_loaded = pyqtSignal(str, list)
    load_failed = pyqtSignal(str, str)

    def __init__(self, engine: TTSEngine) -> None:
        super().__init__()
        self._engine = engine

    def run(self) -> None:
        try:
            voices = self._engine.list_voices()
            self.voices_loaded.emit(self._engine.engine_id, voices)
        except Exception as exc:
            self.load_failed.emit(self._engine.engine_id, str(exc))


class PreviewVoiceWorker(QThread):
    """Synthesizes a short sample MP3 so the user can test voice and speed."""

    preview_ready = pyqtSignal(str)
    preview_failed = pyqtSignal(str)
    log_message = pyqtSignal(str)

    def __init__(self, engine: TTSEngine, voice: VoiceInfo, speed: float, sample_text: str) -> None:
        super().__init__()
        self._engine = engine
        self._voice = voice
        self._speed = speed
        self._sample_text = sample_text
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="tts_preview_"))
        try:
            raw_chunk = temp_dir / f"sample{self._engine.chunk_ext}"
            self._engine.synthesize_chunk(
                text=self._sample_text,
                voice=self._voice,
                speed=self._speed,
                output_path=raw_chunk,
                cancel_event=self._cancel_event,
                on_log=self.log_message.emit,
            )

            preview_mp3 = Path(tempfile.gettempdir()) / f"tts_app_preview_{time.time_ns()}.mp3"
            merge_chunks_to_mp3(
                chunk_files=[raw_chunk],
                output_mp3=preview_mp3,
                is_mp3_input=(self._engine.chunk_ext == ".mp3"),
                bitrate="128k",
                cancel_event=self._cancel_event,
            )
            self.preview_ready.emit(str(preview_mp3))
        except InterruptedError:
            self.preview_failed.emit("Đã hủy nghe thử.")
        except Exception as exc:
            self.preview_failed.emit(str(exc))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class BatchTTSWorker(QThread):
    """Converts a batch of text files to MP3 with chunk-level progress and cancellation."""

    file_status_changed = pyqtSignal(int, str)
    chunk_progress_changed = pyqtSignal(int, int, str)
    overall_progress_changed = pyqtSignal(int, int)
    log_message = pyqtSignal(str)
    finished_batch = pyqtSignal(int, int, int, bool)

    def __init__(self, config: BatchJobConfig) -> None:
        super().__init__()
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        cfg = self._config
        total_files = len(cfg.files)
        success_count = 0
        skipped_count = 0
        error_count = 0
        cancelled = False

        max_chars = cfg.chunk_size_override or cfg.engine.recommended_chunk_chars
        self.log_message.emit(
            f"Bắt đầu chuyển {total_files} file | Engine: {cfg.engine.engine_id} | "
            f"Giọng: {cfg.voice.id} | Tốc độ: {cfg.speed:.2f}x | Chunk: {max_chars} ký tự"
        )

        for row, txt_path in enumerate(cfg.files):
            if self._cancel_event.is_set():
                cancelled = True
                self.file_status_changed.emit(row, "Đã hủy")
                continue

            try:
                rel_path = txt_path.relative_to(cfg.input_root)
            except ValueError:
                rel_path = Path(txt_path.name)

            output_mp3 = (cfg.output_root / rel_path).with_suffix(".mp3")

            if cfg.skip_existing and output_mp3.exists() and output_mp3.stat().st_size > 0:
                skipped_count += 1
                self.file_status_changed.emit(row, "Bỏ qua (đã có)")
                self.log_message.emit(f"[{row + 1}/{total_files}] Bỏ qua: {rel_path} (đã tồn tại MP3)")
                self.overall_progress_changed.emit(row + 1, total_files)
                continue

            file_start = time.monotonic()
            temp_dir = output_mp3.parent / f".tmp_{output_mp3.stem}"
            try:
                text = read_text_file(txt_path)
                if not text:
                    skipped_count += 1
                    self.file_status_changed.emit(row, "Bỏ qua (file rỗng)")
                    self.log_message.emit(f"[{row + 1}/{total_files}] Bỏ qua: {rel_path} (không có nội dung)")
                    self.overall_progress_changed.emit(row + 1, total_files)
                    continue

                chunks = split_text_chunks(text, max_chars=max_chars)
                total_chunks = len(chunks)
                self.log_message.emit(
                    f"[{row + 1}/{total_files}] Đang xử lý: {rel_path} "
                    f"({len(text):,} ký tự → {total_chunks} đoạn)"
                )

                if temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                temp_dir.mkdir(parents=True, exist_ok=True)

                chunk_files: list[Path] = []
                for idx, chunk_text in enumerate(chunks, start=1):
                    if self._cancel_event.is_set():
                        raise InterruptedError("Đã hủy bởi người dùng.")

                    self.file_status_changed.emit(row, f"Đang đọc ({idx}/{total_chunks})")
                    self.chunk_progress_changed.emit(idx - 1, total_chunks, txt_path.name)

                    chunk_path = temp_dir / f"chunk_{idx:05d}{cfg.engine.chunk_ext}"
                    cfg.engine.synthesize_chunk(
                        text=chunk_text,
                        voice=cfg.voice,
                        speed=cfg.speed,
                        output_path=chunk_path,
                        cancel_event=self._cancel_event,
                        on_log=self.log_message.emit,
                    )
                    chunk_files.append(chunk_path)
                    self.chunk_progress_changed.emit(idx, total_chunks, txt_path.name)

                self.file_status_changed.emit(row, "Đang ghép MP3...")
                merge_chunks_to_mp3(
                    chunk_files=chunk_files,
                    output_mp3=output_mp3,
                    is_mp3_input=(cfg.engine.chunk_ext == ".mp3"),
                    bitrate=cfg.bitrate,
                    cancel_event=self._cancel_event,
                )

                elapsed = time.monotonic() - file_start
                size_mb = output_mp3.stat().st_size / (1024 * 1024)
                success_count += 1
                self.file_status_changed.emit(row, f"Xong ({size_mb:.1f} MB)")
                self.log_message.emit(
                    f"  ✓ Hoàn tất: {output_mp3.name} ({size_mb:.2f} MB, {elapsed:.1f}s)"
                )
            except InterruptedError:
                cancelled = True
                self.file_status_changed.emit(row, "Đã hủy")
                self.log_message.emit(f"  ! Đã dừng tại file: {rel_path}")
                break
            except Exception as exc:
                error_count += 1
                self.file_status_changed.emit(row, "Lỗi")
                self.log_message.emit(f"  ✗ Lỗi file {rel_path}: {exc}")
            finally:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)

            self.overall_progress_changed.emit(row + 1, total_files)

        self.finished_batch.emit(success_count, skipped_count, error_count, cancelled)
