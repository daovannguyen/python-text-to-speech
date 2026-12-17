"""FFmpeg-based audio chunk merger and WAV-to-MP3 encoder for long audio files."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import static_ffmpeg

_FFMPEG_INITIALIZED = False


def get_ffmpeg_executable() -> str:
    """Return path to ffmpeg executable, initializing static_ffmpeg if needed."""
    global _FFMPEG_INITIALIZED
    if not _FFMPEG_INITIALIZED:
        static_ffmpeg.add_paths()
        _FFMPEG_INITIALIZED = True

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("Không tìm thấy ffmpeg. Vui lòng kiểm tra gói static-ffmpeg.")
    return ffmpeg_path


def _escape_concat_path(path: Path) -> str:
    """Escape a file path for FFmpeg concat demuxer list files."""
    resolved = path.resolve().as_posix()
    return resolved.replace("'", "'\\''")


def merge_chunks_to_mp3(
    chunk_files: list[Path],
    output_mp3: Path,
    is_mp3_input: bool,
    bitrate: str = "128k",
    cancel_event: threading.Event | None = None,
) -> None:
    """Merge audio chunks into a single valid MP3 file using ffmpeg."""
    if not chunk_files:
        raise ValueError("Danh sách chunk âm thanh rỗng.")

    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_executable()

    # Fast path for single already-MP3 file: still remux via ffmpeg to guarantee clean headers
    concat_list_path = chunk_files[0].parent / "_concat_list.txt"
    lines = [f"file '{_escape_concat_path(chunk)}'" for chunk in chunk_files]
    concat_list_path.write_text("\n".join(lines), encoding="utf-8")

    temp_output = output_mp3.with_suffix(".tmp.mp3")
    if temp_output.exists():
        temp_output.unlink()

    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
    ]

    if is_mp3_input:
        cmd.extend(["-c", "copy"])
    else:
        cmd.extend(["-c:a", "libmp3lame", "-b:a", bitrate, "-q:a", "2"])

    cmd.append(str(temp_output))

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )

    while process.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
            if temp_output.exists():
                temp_output.unlink(missing_ok=True)
            raise InterruptedError("Đã hủy quá trình ghép file MP3.")
        time.sleep(0.1)

    _, stderr_bytes = process.communicate()
    if process.returncode != 0:
        if temp_output.exists():
            temp_output.unlink(missing_ok=True)
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg ghép file thất bại (code {process.returncode}): {stderr_text}")

    temp_output.replace(output_mp3)
