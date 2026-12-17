"""Main PyQt6 desktop window for Batch Text-to-MP3 conversion."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..engines import EdgeTTSEngine, PiperTTSEngine, SapiTTSEngine, TTSEngine, VoiceInfo
from ..text_chunker import natural_sort_key
from ..worker import BatchJobConfig, BatchTTSWorker, PreviewVoiceWorker, VoiceLoaderWorker

_VI_SAMPLE = "Xin chào, đây là bản nghe thử giọng đọc và tốc độ bạn vừa chọn."
_EN_SAMPLE = "Hello, this is a quick preview of the selected voice and speaking speed."


class MainWindow(QMainWindow):
    """Desktop GUI for batch converting a folder of .txt files to .mp3."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Batch Text-to-MP3 Converter (Edge-TTS / Piper ONNX / Windows SAPI5)")
        self.resize(980, 760)

        self._engines: list[TTSEngine] = [
            EdgeTTSEngine(),
            PiperTTSEngine(),
            SapiTTSEngine(),
        ]
        self._voices_by_engine: dict[str, list[VoiceInfo]] = {}
        self._filtered_voices: list[VoiceInfo] = []
        self._scanned_files: list[Path] = []

        self._voice_loader: VoiceLoaderWorker | None = None
        self._preview_worker: PreviewVoiceWorker | None = None
        self._batch_worker: BatchTTSWorker | None = None

        self._last_preview_file: Path | None = None
        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(1.0)
        self._media_player = QMediaPlayer(self)
        self._media_player.setAudioOutput(self._audio_output)

        self._build_ui()
        self._connect_signals()
        self._load_voices_for_current_engine()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)
        root_layout.setContentsMargins(12, 12, 12, 12)

        # 1. Folder selection group
        folder_group = QGroupBox("1. Chọn thư mục văn bản (.txt) & thư mục lưu MP3")
        folder_grid = QGridLayout(folder_group)

        self._input_dir_edit = QLineEdit()
        self._input_dir_edit.setPlaceholderText("Chọn thư mục chứa các file .txt...")
        self._browse_input_btn = QPushButton("Chọn thư mục...")
        self._include_subfolders_cb = QCheckBox("Quét cả thư mục con")

        self._output_dir_edit = QLineEdit()
        self._output_dir_edit.setPlaceholderText("Mặc định: <Thư mục nguồn>/output_mp3")
        self._browse_output_btn = QPushButton("Chọn thư mục...")
        self._open_output_btn = QPushButton("Mở thư mục đích")

        folder_grid.addWidget(QLabel("Thư mục .txt:"), 0, 0)
        folder_grid.addWidget(self._input_dir_edit, 0, 1)
        folder_grid.addWidget(self._browse_input_btn, 0, 2)
        folder_grid.addWidget(self._include_subfolders_cb, 0, 3)

        folder_grid.addWidget(QLabel("Thư mục .mp3:"), 1, 0)
        folder_grid.addWidget(self._output_dir_edit, 1, 1)
        folder_grid.addWidget(self._browse_output_btn, 1, 2)
        folder_grid.addWidget(self._open_output_btn, 1, 3)

        root_layout.addWidget(folder_group)

        # 2. TTS configuration & Speed group
        tts_group = QGroupBox("2. Cấu hình TTS, Giọng đọc & Tốc độ (Speed)")
        tts_grid = QGridLayout(tts_group)

        self._engine_combo = QComboBox()
        for engine in self._engines:
            self._engine_combo.addItem(engine.display_name, engine.engine_id)

        self._refresh_voices_btn = QPushButton("Tải lại giọng")

        self._lang_filter_combo = QComboBox()
        self._lang_filter_combo.addItem("Tất cả ngôn ngữ", "all")
        self._lang_filter_combo.addItem("Tiếng Việt (vi)", "vi")
        self._lang_filter_combo.addItem("Tiếng Anh (en)", "en")

        self._voice_search_edit = QLineEdit()
        self._voice_search_edit.setPlaceholderText("Lọc nhanh tên giọng (vd: HoaiMy, NamMinh, Aria...)")

        self._voice_combo = QComboBox()
        self._voice_combo.setMinimumWidth(360)

        # Speed controls (0.50x to 2.00x)
        speed_row = QHBoxLayout()
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(50, 200)
        self._speed_slider.setSingleStep(5)
        self._speed_slider.setValue(100)

        self._speed_spin = QDoubleSpinBox()
        self._speed_spin.setRange(0.50, 2.00)
        self._speed_spin.setSingleStep(0.05)
        self._speed_spin.setDecimals(2)
        self._speed_spin.setSuffix("x")
        self._speed_spin.setValue(1.00)

        speed_row.addWidget(self._speed_slider, stretch=1)
        speed_row.addWidget(self._speed_spin)

        self._preset_buttons: list[tuple[QPushButton, float]] = []
        for preset_val in (0.8, 1.0, 1.25, 1.5):
            btn = QPushButton(f"{preset_val:g}x")
            btn.setFixedWidth(48)
            speed_row.addWidget(btn)
            self._preset_buttons.append((btn, preset_val))

        # Preview voice row (in-app playback)
        preview_row = QHBoxLayout()
        self._preview_text_edit = QLineEdit()
        self._preview_text_edit.setPlaceholderText(
            "Nhập câu muốn nghe thử (để trống sẽ dùng câu mẫu theo ngôn ngữ giọng)..."
        )
        self._preview_btn = QPushButton("▶ Nghe thử")
        self._preview_btn.setMinimumWidth(95)
        self._stop_preview_btn = QPushButton("■ Dừng nghe")
        self._stop_preview_btn.setMinimumWidth(95)
        self._stop_preview_btn.setEnabled(False)
        self._preview_status_label = QLabel("")
        self._preview_status_label.setMinimumWidth(80)

        preview_row.addWidget(self._preview_text_edit, stretch=1)
        preview_row.addWidget(self._preview_btn)
        preview_row.addWidget(self._stop_preview_btn)
        preview_row.addWidget(self._preview_status_label)

        # Options row
        options_row = QHBoxLayout()
        self._skip_existing_cb = QCheckBox("Bỏ qua file MP3 đã tồn tại (Resume)")
        self._skip_existing_cb.setChecked(True)

        self._bitrate_combo = QComboBox()
        self._bitrate_combo.addItem("128 kbps (Tiêu chuẩn - gọn nhẹ)", "128k")
        self._bitrate_combo.addItem("192 kbps (Chất lượng cao)", "192k")

        options_row.addWidget(self._skip_existing_cb)
        options_row.addStretch(1)
        options_row.addWidget(QLabel("Bitrate MP3 (Offline):"))
        options_row.addWidget(self._bitrate_combo)

        tts_grid.addWidget(QLabel("Engine TTS:"), 0, 0)
        tts_grid.addWidget(self._engine_combo, 0, 1, 1, 2)
        tts_grid.addWidget(self._refresh_voices_btn, 0, 3)

        tts_grid.addWidget(QLabel("Lọc giọng:"), 1, 0)
        tts_grid.addWidget(self._lang_filter_combo, 1, 1)
        tts_grid.addWidget(self._voice_search_edit, 1, 2, 1, 2)

        tts_grid.addWidget(QLabel("Giọng đọc:"), 2, 0)
        tts_grid.addWidget(self._voice_combo, 2, 1, 1, 3)

        tts_grid.addWidget(QLabel("Tốc độ đọc:"), 3, 0)
        tts_grid.addLayout(speed_row, 3, 1, 1, 3)

        tts_grid.addWidget(QLabel("Nghe thử giọng:"), 4, 0)
        tts_grid.addLayout(preview_row, 4, 1, 1, 3)

        tts_grid.addLayout(options_row, 5, 0, 1, 4)
        root_layout.addWidget(tts_group)

        # 3. File list table
        files_group = QGroupBox("3. Danh sách file .txt sẽ chuyển đổi")
        files_layout = QVBoxLayout(files_group)

        self._files_summary_label = QLabel("Chưa chọn thư mục.")
        files_layout.addWidget(self._files_summary_label)

        self._file_table = QTableWidget(0, 3)
        self._file_table.setHorizontalHeaderLabels(["File .txt", "Dung lượng", "Trạng thái"])
        self._file_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._file_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self._file_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        files_layout.addWidget(self._file_table)

        root_layout.addWidget(files_group, stretch=2)

        # 4. Progress, controls & log
        progress_group = QGroupBox("4. Tiến trình & Nhật ký")
        progress_layout = QVBoxLayout(progress_group)

        chunk_row = QHBoxLayout()
        self._chunk_label = QLabel("File hiện tại:")
        self._chunk_progress = QProgressBar()
        self._chunk_progress.setValue(0)
        chunk_row.addWidget(self._chunk_label)
        chunk_row.addWidget(self._chunk_progress, stretch=1)

        overall_row = QHBoxLayout()
        self._overall_label = QLabel("Tổng tiến độ:")
        self._overall_progress = QProgressBar()
        self._overall_progress.setValue(0)
        overall_row.addWidget(self._overall_label)
        overall_row.addWidget(self._overall_progress, stretch=1)

        action_row = QHBoxLayout()
        self._start_btn = QPushButton("Bắt đầu chuyển sang MP3")
        self._start_btn.setMinimumHeight(36)
        self._stop_btn = QPushButton("Dừng")
        self._stop_btn.setMinimumHeight(36)
        self._stop_btn.setEnabled(False)
        action_row.addWidget(self._start_btn, stretch=2)
        action_row.addWidget(self._stop_btn, stretch=1)

        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumBlockCount(1000)

        progress_layout.addLayout(chunk_row)
        progress_layout.addLayout(overall_row)
        progress_layout.addLayout(action_row)
        progress_layout.addWidget(self._log_box)

        root_layout.addWidget(progress_group, stretch=2)

    def _connect_signals(self) -> None:
        self._browse_input_btn.clicked.connect(self._handle_browse_input_clicked)
        self._browse_output_btn.clicked.connect(self._handle_browse_output_clicked)
        self._open_output_btn.clicked.connect(self._handle_open_output_clicked)
        self._include_subfolders_cb.stateChanged.connect(self._scan_input_folder)
        self._input_dir_edit.editingFinished.connect(self._scan_input_folder)

        self._engine_combo.currentIndexChanged.connect(self._load_voices_for_current_engine)
        self._refresh_voices_btn.clicked.connect(self._handle_refresh_voices_clicked)
        self._lang_filter_combo.currentIndexChanged.connect(self._apply_voice_filter)
        self._voice_search_edit.textChanged.connect(self._apply_voice_filter)

        self._speed_slider.valueChanged.connect(self._handle_slider_changed)
        self._speed_spin.valueChanged.connect(self._handle_spin_changed)
        for btn, preset_val in self._preset_buttons:
            btn.clicked.connect(lambda _checked=False, v=preset_val: self._speed_spin.setValue(v))

        self._preview_btn.clicked.connect(self._handle_preview_clicked)
        self._stop_preview_btn.clicked.connect(self._handle_stop_preview_clicked)
        self._media_player.playbackStateChanged.connect(self._handle_playback_state_changed)
        self._start_btn.clicked.connect(self._handle_start_clicked)
        self._stop_btn.clicked.connect(self._handle_stop_clicked)

    def _current_engine(self) -> TTSEngine:
        return self._engines[self._engine_combo.currentIndex()]

    def _current_voice(self) -> VoiceInfo | None:
        idx = self._voice_combo.currentIndex()
        if idx < 0 or idx >= len(self._filtered_voices):
            return None
        return self._filtered_voices[idx]

    def _append_log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._log_box.appendPlainText(f"[{timestamp}] {message}")

    def _handle_slider_changed(self, value: int) -> None:
        self._speed_spin.blockSignals(True)
        self._speed_spin.setValue(value / 100.0)
        self._speed_spin.blockSignals(False)

    def _handle_spin_changed(self, value: float) -> None:
        self._speed_slider.blockSignals(True)
        self._speed_slider.setValue(round(value * 100))
        self._speed_slider.blockSignals(False)

    def _handle_browse_input_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa các file .txt")
        if not folder:
            return
        self._input_dir_edit.setText(folder)
        default_output = str(Path(folder) / "output_mp3")
        self._output_dir_edit.setText(default_output)
        self._scan_input_folder()

    def _handle_browse_output_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu file MP3")
        if folder:
            self._output_dir_edit.setText(folder)

    def _handle_open_output_clicked(self) -> None:
        out_text = self._output_dir_edit.text().strip()
        if not out_text:
            QMessageBox.information(self, "Thông báo", "Chưa chọn thư mục đầu ra.")
            return
        out_path = Path(out_text)
        out_path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out_path))

    def _scan_input_folder(self) -> None:
        folder_text = self._input_dir_edit.text().strip()
        self._scanned_files = []
        self._file_table.setRowCount(0)

        if not folder_text:
            self._files_summary_label.setText("Chưa chọn thư mục.")
            return

        folder = Path(folder_text)
        if not folder.exists() or not folder.is_dir():
            self._files_summary_label.setText("Thư mục không tồn tại.")
            return

        pattern = "**/*.txt" if self._include_subfolders_cb.isChecked() else "*.txt"
        files = [p for p in folder.glob(pattern) if p.is_file()]
        files.sort(key=natural_sort_key)
        self._scanned_files = files

        self._file_table.setRowCount(len(files))
        total_kb = 0.0
        for row, path in enumerate(files):
            try:
                rel_display = str(path.relative_to(folder))
            except ValueError:
                rel_display = path.name
            size_kb = path.stat().st_size / 1024.0
            total_kb += size_kb

            self._file_table.setItem(row, 0, QTableWidgetItem(rel_display))
            self._file_table.setItem(row, 1, QTableWidgetItem(f"{size_kb:,.1f} KB"))
            self._file_table.setItem(row, 2, QTableWidgetItem("Chờ"))

        self._files_summary_label.setText(
            f"Tìm thấy {len(files)} file .txt (tổng {total_kb:,.1f} KB)."
        )

    def _handle_refresh_voices_clicked(self) -> None:
        engine = self._current_engine()
        self._voices_by_engine.pop(engine.engine_id, None)
        if hasattr(engine, "_cached_voices"):
            engine._cached_voices.clear()
        self._load_voices_for_current_engine()

    def _load_voices_for_current_engine(self) -> None:
        engine = self._current_engine()
        if engine.engine_id in self._voices_by_engine:
            self._apply_voice_filter()
            return

        self._voice_combo.clear()
        self._voice_combo.addItem("Đang tải danh sách giọng...")
        self._voice_combo.setEnabled(False)
        self._refresh_voices_btn.setEnabled(False)

        self._voice_loader = VoiceLoaderWorker(engine)
        self._voice_loader.voices_loaded.connect(self._handle_voices_loaded)
        self._voice_loader.load_failed.connect(self._handle_voices_load_failed)
        self._voice_loader.start()

    def _handle_voices_loaded(self, engine_id: str, voices: list[VoiceInfo]) -> None:
        self._voices_by_engine[engine_id] = voices
        self._voice_combo.setEnabled(True)
        self._refresh_voices_btn.setEnabled(True)
        if self._current_engine().engine_id == engine_id:
            self._apply_voice_filter()
            self._append_log(f"Đã tải {len(voices)} giọng cho engine '{engine_id}'.")

    def _handle_voices_load_failed(self, engine_id: str, error_msg: str) -> None:
        self._voice_combo.setEnabled(True)
        self._refresh_voices_btn.setEnabled(True)
        self._voice_combo.clear()
        self._append_log(f"Lỗi tải giọng cho '{engine_id}': {error_msg}")

    def _apply_voice_filter(self) -> None:
        engine_id = self._current_engine().engine_id
        all_voices = self._voices_by_engine.get(engine_id, [])
        lang_code = self._lang_filter_combo.currentData()
        query = self._voice_search_edit.text().strip().lower()

        filtered: list[VoiceInfo] = []
        for voice in all_voices:
            if lang_code != "all" and not voice.locale.lower().startswith(lang_code):
                continue
            if query and query not in voice.display_label.lower() and query not in voice.id.lower():
                continue
            filtered.append(voice)

        self._filtered_voices = filtered
        self._voice_combo.clear()
        for voice in filtered:
            self._voice_combo.addItem(voice.display_label, voice.id)

    def _cleanup_preview_file(self) -> None:
        self._media_player.stop()
        self._media_player.setSource(QUrl())
        if self._last_preview_file is not None and self._last_preview_file.exists():
            try:
                self._last_preview_file.unlink()
            except OSError:
                pass
        self._last_preview_file = None

    def _handle_preview_clicked(self) -> None:
        voice = self._current_voice()
        if voice is None:
            QMessageBox.warning(self, "Thiếu giọng đọc", "Vui lòng chọn một giọng đọc trước.")
            return

        self._cleanup_preview_file()
        engine = self._current_engine()
        speed = self._speed_spin.value()
        custom_text = self._preview_text_edit.text().strip()
        if custom_text:
            sample_text = custom_text
        else:
            sample_text = _VI_SAMPLE if voice.locale.lower().startswith("vi") else _EN_SAMPLE

        self._preview_btn.setEnabled(False)
        self._stop_preview_btn.setEnabled(True)
        self._preview_status_label.setText("Đang tạo...")
        self._append_log(f"Đang tạo bản nghe thử ({engine.engine_id} | {voice.id} | {speed:.2f}x)...")

        self._preview_worker = PreviewVoiceWorker(engine, voice, speed, sample_text)
        self._preview_worker.log_message.connect(self._append_log)
        self._preview_worker.preview_ready.connect(self._handle_preview_ready)
        self._preview_worker.preview_failed.connect(self._handle_preview_failed)
        self._preview_worker.start()

    def _handle_stop_preview_clicked(self) -> None:
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_worker.cancel()
        self._cleanup_preview_file()
        self._preview_btn.setEnabled(True)
        self._stop_preview_btn.setEnabled(False)
        self._preview_status_label.setText("")

    def _handle_preview_ready(self, mp3_path: str) -> None:
        self._last_preview_file = Path(mp3_path)
        self._preview_btn.setEnabled(True)
        self._stop_preview_btn.setEnabled(True)
        self._preview_status_label.setText("Đang phát...")
        self._append_log("Đang phát bản nghe thử trực tiếp trong ứng dụng.")
        self._media_player.setSource(QUrl.fromLocalFile(mp3_path))
        self._media_player.play()

    def _handle_preview_failed(self, error_msg: str) -> None:
        self._preview_btn.setEnabled(True)
        self._stop_preview_btn.setEnabled(False)
        self._preview_status_label.setText("")
        self._append_log(f"Lỗi nghe thử: {error_msg}")
        if "Đã hủy" not in error_msg:
            QMessageBox.warning(self, "Lỗi nghe thử", error_msg)

    def _handle_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState:
            if self._preview_worker is None or not self._preview_worker.isRunning():
                self._stop_preview_btn.setEnabled(False)
                self._preview_status_label.setText("")

    def _set_running_state(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._browse_input_btn.setEnabled(not running)
        self._browse_output_btn.setEnabled(not running)
        self._engine_combo.setEnabled(not running)
        self._voice_combo.setEnabled(not running)
        self._preview_btn.setEnabled(not running)
        self._include_subfolders_cb.setEnabled(not running)

    def _handle_start_clicked(self) -> None:
        if not self._scanned_files:
            QMessageBox.warning(self, "Không có file", "Vui lòng chọn thư mục có chứa file .txt.")
            return

        voice = self._current_voice()
        if voice is None:
            QMessageBox.warning(self, "Thiếu giọng đọc", "Vui lòng chọn một giọng đọc.")
            return

        input_root = Path(self._input_dir_edit.text().strip())
        out_text = self._output_dir_edit.text().strip()
        output_root = Path(out_text) if out_text else input_root / "output_mp3"
        self._output_dir_edit.setText(str(output_root))

        for row in range(self._file_table.rowCount()):
            self._file_table.setItem(row, 2, QTableWidgetItem("Chờ"))

        self._chunk_progress.setValue(0)
        self._overall_progress.setMaximum(len(self._scanned_files))
        self._overall_progress.setValue(0)

        config = BatchJobConfig(
            input_root=input_root,
            output_root=output_root,
            files=list(self._scanned_files),
            engine=self._current_engine(),
            voice=voice,
            speed=self._speed_spin.value(),
            skip_existing=self._skip_existing_cb.isChecked(),
            bitrate=str(self._bitrate_combo.currentData()),
        )

        self._set_running_state(True)
        self._batch_worker = BatchTTSWorker(config)
        self._batch_worker.file_status_changed.connect(self._handle_file_status_changed)
        self._batch_worker.chunk_progress_changed.connect(self._handle_chunk_progress_changed)
        self._batch_worker.overall_progress_changed.connect(self._handle_overall_progress_changed)
        self._batch_worker.log_message.connect(self._append_log)
        self._batch_worker.finished_batch.connect(self._handle_batch_finished)
        self._batch_worker.start()

    def _handle_stop_clicked(self) -> None:
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._stop_btn.setEnabled(False)
            self._append_log("Đang yêu cầu dừng sau đoạn hiện tại...")
            self._batch_worker.cancel()

    def _handle_file_status_changed(self, row: int, status: str) -> None:
        self._file_table.setItem(row, 2, QTableWidgetItem(status))

    def _handle_chunk_progress_changed(self, current: int, total: int, filename: str) -> None:
        self._chunk_label.setText(f"File hiện tại ({filename}):")
        self._chunk_progress.setMaximum(max(1, total))
        self._chunk_progress.setValue(current)

    def _handle_overall_progress_changed(self, done: int, total: int) -> None:
        self._overall_progress.setMaximum(max(1, total))
        self._overall_progress.setValue(done)

    def _handle_batch_finished(
        self,
        success_count: int,
        skipped_count: int,
        error_count: int,
        cancelled: bool,
    ) -> None:
        self._set_running_state(False)
        self._chunk_label.setText("File hiện tại:")

        summary = (
            f"Hoàn tất! Thành công: {success_count} | Bỏ qua: {skipped_count} | Lỗi: {error_count}"
            if not cancelled
            else f"Đã dừng giữa chừng. Thành công: {success_count} | Bỏ qua: {skipped_count} | Lỗi: {error_count}"
        )
        self._append_log(summary)
        QMessageBox.information(self, "Kết quả chuyển đổi", summary)

    def closeEvent(self, event) -> None:
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_worker.cancel()
            self._preview_worker.wait(2000)
        self._cleanup_preview_file()
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self._batch_worker.wait(3000)
        super().closeEvent(event)
