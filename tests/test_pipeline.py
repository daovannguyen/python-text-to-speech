"""Automated verification tests for text chunking, TTS engines, FFmpeg merge, and PyQt6 UI."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio_merger import merge_chunks_to_mp3
from app.engines import EdgeTTSEngine, PiperTTSEngine, SapiTTSEngine
from app.text_chunker import natural_sort_key, read_text_file, split_text_chunks


def test_text_chunker_long_text() -> None:
    paragraph = (
        "Đây là một đoạn văn bản tiếng Việt khá dài để kiểm tra thuật toán chia đoạn thông minh. "
        "Thuật toán phải giữ nguyên vẹn từng câu, không cắt ngang từ và đảm bảo độ dài mỗi phần không vượt giới hạn. "
        "This English sentence verifies mixed-language punctuation handling! "
    )
    long_text = "\n\n".join(f"Đoạn {i}: {paragraph}" for i in range(1, 80))
    assert len(long_text) > 15_000

    chunks = split_text_chunks(long_text, max_chars=2500)
    assert len(chunks) >= 7
    for chunk in chunks:
        assert 0 < len(chunk) <= 2500

    # Natural sort check
    names = [Path("ch10.txt"), Path("ch2.txt"), Path("ch1.txt")]
    names.sort(key=natural_sort_key)
    assert [p.name for p in names] == ["ch1.txt", "ch2.txt", "ch10.txt"]

    # Encoding fallback check
    with tempfile.TemporaryDirectory() as tmp:
        sample_file = Path(tmp) / "utf8_bom.txt"
        sample_file.write_text("Xin chào\r\n\r\n\r\nThế giới", encoding="utf-8-sig")
        assert read_text_file(sample_file) == "Xin chào\n\nThế giới"

    print(f"[PASS] text_chunker: {len(long_text):,} chars -> {len(chunks)} chunks")


def test_edge_tts_multi_chunk_merge() -> None:
    engine = EdgeTTSEngine()
    voices = engine.list_voices()
    assert len(voices) > 0
    vi_voice = next((v for v in voices if v.locale.lower().startswith("vi-")), voices[0])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        c1 = tmp_dir / "c1.mp3"
        c2 = tmp_dir / "c2.mp3"
        out_mp3 = tmp_dir / "merged_edge.mp3"

        engine.synthesize_chunk("Xin chào, đây là đoạn thứ nhất.", vi_voice, 1.25, c1)
        engine.synthesize_chunk("Và đây là đoạn thứ hai sau khi ghép nối.", vi_voice, 1.25, c2)
        merge_chunks_to_mp3([c1, c2], out_mp3, is_mp3_input=True)

        assert out_mp3.exists() and out_mp3.stat().st_size > 2000
        print(
            f"[PASS] edge-tts + ffmpeg concat: voice={vi_voice.id}, "
            f"output={out_mp3.stat().st_size:,} bytes"
        )


def test_sapi_multi_chunk_merge() -> None:
    engine = SapiTTSEngine()
    voices = engine.list_voices()
    assert len(voices) > 0
    voice = voices[0]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        c1 = tmp_dir / "c1.wav"
        c2 = tmp_dir / "c2.wav"
        out_mp3 = tmp_dir / "merged_sapi.mp3"

        engine.synthesize_chunk("Hello from chunk one.", voice, 1.25, c1)
        engine.synthesize_chunk("Hello from chunk two.", voice, 1.25, c2)
        merge_chunks_to_mp3([c1, c2], out_mp3, is_mp3_input=False, bitrate="128k")

        assert out_mp3.exists() and out_mp3.stat().st_size > 2000
        print(
            f"[PASS] pyttsx3 SAPI5 + ffmpeg encode: voice={voice.name}, "
            f"output={out_mp3.stat().st_size:,} bytes"
        )


def test_piper_voice_listing() -> None:
    engine = PiperTTSEngine()
    voices = engine.list_voices()
    assert any(v.locale == "vi-VN" for v in voices)
    assert any(v.locale == "en-US" for v in voices)
    print(f"[PASS] piper-tts voice listing: {len(voices)} preset/local voices")


def test_ui_instantiation() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    if window._voice_loader is not None:
        window._voice_loader.wait(10_000)
    window.close()
    app.quit()
    print("[PASS] PyQt6 MainWindow instantiated and closed cleanly")


if __name__ == "__main__":
    test_text_chunker_long_text()
    test_edge_tts_multi_chunk_merge()
    test_sapi_multi_chunk_merge()
    test_piper_voice_listing()
    test_ui_instantiation()
    print("\nALL VERIFICATION TESTS PASSED!")
