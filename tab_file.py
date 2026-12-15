# tab_file.py - Tab xử lý tập tin âm thanh
import sys
import os
import re
import json
import unicodedata
import copy

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                             QFileDialog, QProgressBar, QTextEdit, QComboBox, QSlider, 
                             QCheckBox, QFrame, QFormLayout, QMessageBox, QToolButton, 
                             QTabWidget, QStyle, QDialog)
from PyQt6.QtCore import Qt, QUrl, QTimer, QThread, pyqtSignal, QObject, QEvent
from PyQt6.QtGui import QTextCursor, QKeySequence, QShortcut
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput

from core.config import BASE_DIR, COLORS, MODEL_DOWNLOAD_INFO, DEBUG_LOGGING, ALLOWED_THREADS
from core.config import get_speaker_embedding_models, is_diarization_available
from core.utils import normalize_vietnamese
from core.asr_json import serialize_segments, deserialize_segments, load_asr_json, save_asr_json as _save_asr_json_file, deserialize_overlap_segments
from common import (DragDropLabel, SearchWidget, ClickableTextEdit,
                    SpeakerRenameDialog, SplitSpeakerDialog, SpeakerDiarizationThread,
                    SpeakerProfilesDialog,
                    TranscriberThread, show_missing_model_dialog,
                    qss_checkbox, speaker_theme_color, remember_recording_file)

DIARIZATION_AVAILABLE = is_diarization_available()
SPEAKER_EMBEDDING_MODELS = get_speaker_embedding_models()

class FastJSONLoadThread(QThread):
    progress_updated = pyqtSignal(int, str)
    finished_loading = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, json_path, parent=None):
        super().__init__(parent)
        self.json_path = json_path
        
    def run(self):
        try:
            self.progress_updated.emit(10, "Đang đọc file JSON...")
            data = load_asr_json(self.json_path)

            self.progress_updated.emit(40, "Đang xử lý dữ liệu...")
            segments, speaker_mapping, speaker_colors, has_speakers = deserialize_segments(data)

            self.progress_updated.emit(75, "Đang chuẩn bị hiển thị...")

            # Lưu trữ vào self, KO truyền qua signal để tránh PyQt pickling lớn gây lag UI
            self.result_segments = segments
            self.result_speaker_mapping = speaker_mapping
            self.result_speaker_colors = speaker_colors
            self.result_has_speakers = has_speakers
            self.result_speaker_diarization_text = data.get('speaker_diarization_text', '')

            self.finished_loading.emit()

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_occurred.emit(str(e))

class SpeakerSamplePrepareThread(QThread):
    """Chuẩn bị mẫu giọng nền cho file mở lại / sau khi phân đoạn lại.

    Đọc WAV 16kHz từ playback cache rồi trích CAM++ — UI không bao giờ chờ:
    đổi tên vẫn nhận ngay, trạng thái "đã nhớ giọng" cập nhật khi worker xong.
    """
    samples_ready = pyqtSignal(object)   # samples: {speaker_id: [(emb, t0, t1), ...]}

    def __init__(self, wav_path, segments, parent=None):
        super().__init__(parent)
        self.wav_path = wav_path
        self.segments = list(segments or [])

    def run(self):
        samples = {}
        try:
            from core.speaker_enroll import extract_speaker_samples, load_audio_16k
            audio = load_audio_16k(self.wav_path)
            samples = extract_speaker_samples(audio, self.segments, None) or {}
        except Exception as e:
            print(f"[SpeakerProfile] prepare failed: {e}")
        self.samples_ready.emit(samples)

class BackgroundAudioConvertThread(QThread):
    finished_converting = pyqtSignal(str) # -> Trả về đường dẫn file wav 16kHz mono

    def __init__(self, audio_path, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def _is_wav_16k_mono(self, path):
        """Check WAV header: đã 16kHz mono chưa?"""
        try:
            import soundfile as sf
            info = sf.info(path)
            return info.samplerate == 16000 and info.channels == 1
        except Exception:
            return False

    def _get_ffmpeg_path(self):
        import sys
        if getattr(sys, 'frozen', False):
            p = os.path.join(os.path.dirname(sys.executable), 'ffmpeg', 'bin', 'ffmpeg.exe')
            if os.path.exists(p):
                return p
        else:
            from common import BASE_DIR
            p = os.path.join(BASE_DIR, 'ffmpeg.exe')
            if os.path.exists(p):
                return p
            p = os.path.join(BASE_DIR, 'ffmpeg', 'bin', 'ffmpeg.exe')
            if os.path.exists(p):
                return p
        return 'ffmpeg'

    def run(self):
        try:
            if self._cancelled:
                return

            file_ext = os.path.splitext(self.audio_path)[1].lower()

            # WAV đã 16kHz mono → dùng trực tiếp, không convert
            if file_ext == '.wav' and self._is_wav_16k_mono(self.audio_path):
                self.finished_converting.emit(self.audio_path)
                return

            if self._cancelled:
                return

            import tempfile
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False, prefix='asr_playback_')
            temp_path = temp_file.name
            temp_file.close()

            ffmpeg_path = self._get_ffmpeg_path()

            try:
                import subprocess
                from core.audio_decode import ffmpeg_error_tail, ffmpeg_resample_filter_candidates

                last_error = ""
                for filter_expr in ffmpeg_resample_filter_candidates():
                    command = [
                        ffmpeg_path,
                        '-hide_banner',
                        '-nostdin',
                        '-loglevel', 'error',
                        '-y',
                        '-i', self.audio_path,
                        '-vn',
                    ]
                    if filter_expr:
                        command += ['-af', filter_expr]
                    command += [
                        '-ar', '16000',
                        '-ac', '1',
                        '-c:a', 'pcm_s16le',
                        temp_path,
                    ]
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                    )
                    if result.returncode == 0:
                        last_error = ""
                        break
                    last_error = ffmpeg_error_tail(result.stderr, result.stdout)
                if last_error:
                    raise RuntimeError(last_error)
                if not self._cancelled:
                    self.finished_converting.emit(temp_path)
                else:
                    # Cancelled giữa chừng, xóa temp
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass
            except Exception as ffmpeg_err:
                print(f"[AudioConvert] FFmpeg failed: {ffmpeg_err}. Falling back to pydub...")
                if self._cancelled:
                    return
                from pydub import AudioSegment
                audio = AudioSegment.from_file(self.audio_path)
                audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
                audio.export(temp_path, format='wav')
                if not self._cancelled:
                    self.finished_converting.emit(temp_path)

        except Exception as e:
            print(f"[AudioConvert] Error: {e}")
            if not self._cancelled:
                self.finished_converting.emit(self.audio_path)  # Fallback to original


class DeviceCalibrationThread(QThread):
    progress_updated = pyqtSignal(str, int)
    finished_calibration = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, mode, model_name=None, speaker_model=None, cpu_threads=4, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.model_name = model_name
        self.speaker_model = speaker_model
        self.cpu_threads = cpu_threads

    def run(self):
        try:
            if self.mode == "detect":
                from core.calibration import detect_calibration_status
                self.finished_calibration.emit(detect_calibration_status())
                return

            from core.calibration import run_device_calibration

            def _progress(message, percent):
                self.progress_updated.emit(str(message), int(percent))

            report = run_device_calibration(
                model_name=self.model_name,
                speaker_model=self.speaker_model,
                cpu_threads=self.cpu_threads,
                callback=_progress,
            )
            self.finished_calibration.emit(report)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_occurred.emit(str(e))


class FileProcessingTab(QWidget):
    """Tab xử lý tập tin âm thanh"""
    
    def __init__(self, parent=None, main_window=None):
        super().__init__(parent)
        self.main_window = main_window
        self.selected_file = None
        self.transcriber = None
        self.default_model_path = os.path.join(BASE_DIR, "models", "zipformer-30m-rnnt-6000h")
        self.segments = []
        self.overlap_segments = []  # parallel entries for overlap regions (opt-in)
        self.current_highlight_index = -1
        self.current_highlight_partner_index = -1  # dual-highlight cho overlap segments
        self._playback_cache = {}  # {original_file_path: temp_wav_path}
        
        # Search state
        self.search_matches = []
        self.current_search_index = -1
        self.last_query = ""
        
        # Debounce timer for render
        self.render_debounce_timer = QTimer(self)
        self.render_debounce_timer.setSingleShot(True)
        self.render_debounce_timer.timeout.connect(self._do_render)
        self.pending_highlight_idx = -1
        self._last_rendered_highlight = -1

        # Media Player Init
        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        self.player.positionChanged.connect(self.on_player_position_changed)
        self.player.durationChanged.connect(self.on_player_duration_changed)
        self.player_duration = 0

        # Paragraph state (from SAT)
        self.paragraphs = []
        
        # Speaker name management
        self.speaker_name_mapping = {}
        self.speaker_colors = {}
        self.block_speaker_names = {}
        self.custom_speaker_names = set()
        self.merged_speaker_blocks = []
        self._speaker_undo_stack = []
        self._speaker_redo_stack = []
        self._speaker_history_limit = 100

        # Hồ sơ giọng nói (speakers.db) — cache vector trong RAM theo speaker_id
        self._spk_sample_cache = {}          # {speaker_id: [(emb, t0, t1), ...]}
        self.speaker_matches = {}            # {speaker_id: {status, suggestion, score}}
        self.speaker_profile_recording_id = None
        self._profile_prepare_thread = None  # QThread chuẩn bị mẫu nền (file cũ)
        self._speaker_window_extract_thread = None  # QThread trích mẫu 1 người
        self._speaker_window_extract_ids = set()    # các speaker đang trích nền
        self._open_rename_dialog = None      # dialog rename đang mở (nếu có)
        self._pending_force_match = False    # nút "🔗 Nhận diện tên" đang chờ worker
        
        # JSON load flag
        self.loaded_from_json = False
        self._user_clicked_timestamp = 0
        
        # Track if JSON has been saved
        self.json_saved = False
        
        # Progress bar animation
        self.spinner_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_idx = 0
        self.current_progress_text = "Đang chờ..."
        self.spinner_timer = QTimer(self)
        self.spinner_timer.timeout.connect(self.update_spinner)
        
        # Initialization flag
        self._initializing = True
        
        self.init_ui()
        self._install_speaker_edit_shortcuts()
        
        self._initializing = False

    def _install_speaker_edit_shortcuts(self):
        self._undo_speaker_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_speaker_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._undo_speaker_shortcut.activated.connect(self.undo_speaker_edit)

        self._redo_speaker_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        self._redo_speaker_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._redo_speaker_shortcut.activated.connect(self.redo_speaker_edit)

    def _speaker_edit_snapshot(self):
        return {
            'segments': copy.deepcopy(self.segments),
            'overlap_segments': copy.deepcopy(getattr(self, 'overlap_segments', [])),
            'speaker_name_mapping': copy.deepcopy(self.speaker_name_mapping),
            'speaker_colors': copy.deepcopy(self.speaker_colors),
            'block_speaker_names': copy.deepcopy(self.block_speaker_names),
            'custom_speaker_names': copy.deepcopy(self.custom_speaker_names),
            'merged_speaker_blocks': copy.deepcopy(self.merged_speaker_blocks),
            'has_speaker_diarization': bool(getattr(self, 'has_speaker_diarization', False)),
            'json_saved': bool(getattr(self, 'json_saved', False)),
        }

    def _restore_speaker_edit_state(self, state, mark_dirty=None, render=True):
        if not state:
            return
        self.segments = copy.deepcopy(state.get('segments', []))
        self.overlap_segments = copy.deepcopy(state.get('overlap_segments', []))
        self.speaker_name_mapping = copy.deepcopy(state.get('speaker_name_mapping', {}))
        self.speaker_colors = copy.deepcopy(state.get('speaker_colors', {}))
        self.block_speaker_names = copy.deepcopy(state.get('block_speaker_names', {}))
        self.custom_speaker_names = copy.deepcopy(state.get('custom_speaker_names', set()))
        self.merged_speaker_blocks = copy.deepcopy(state.get('merged_speaker_blocks', []))
        self.has_speaker_diarization = bool(state.get('has_speaker_diarization', False))
        self.json_saved = bool(state.get('json_saved', False))
        if mark_dirty is True:
            self.json_saved = False
        elif mark_dirty is False:
            self.json_saved = True
        self.current_highlight_index = -1
        self.current_highlight_partner_index = -1
        if render and self.segments:
            self.render_text_content(immediate=True)
        if hasattr(self, 'btn_save_json'):
            self.btn_save_json.setEnabled(bool(self.segments))
        if hasattr(self, 'btn_copy_text'):
            self.btn_copy_text.setEnabled(bool(self.segments))

    def _push_speaker_undo_state(self, state=None):
        snapshot = copy.deepcopy(state) if state is not None else self._speaker_edit_snapshot()
        self._speaker_undo_stack.append(snapshot)
        if len(self._speaker_undo_stack) > self._speaker_history_limit:
            self._speaker_undo_stack.pop(0)
        self._speaker_redo_stack.clear()

    def _clear_speaker_edit_history(self):
        self._speaker_undo_stack.clear()
        self._speaker_redo_stack.clear()

    def _mark_speaker_edit_changed(self):
        self.json_saved = False
        self.merged_speaker_blocks = []

    def undo_speaker_edit(self):
        if not self._speaker_undo_stack:
            return
        self._speaker_redo_stack.append(self._speaker_edit_snapshot())
        state = self._speaker_undo_stack.pop()
        self._restore_speaker_edit_state(state, mark_dirty=True)
        pw = state.get('profile_write')
        if pw:
            self._revert_profile_write(pw, undo=True)

    def redo_speaker_edit(self):
        if not self._speaker_redo_stack:
            return
        self._speaker_undo_stack.append(self._speaker_edit_snapshot())
        state = self._speaker_redo_stack.pop()
        self._restore_speaker_edit_state(state, mark_dirty=True)
        pw = state.get('profile_write')
        if pw:
            self._revert_profile_write(pw, undo=False)

    def _revert_profile_write(self, profile_write, undo=True):
        """Gỡ đúng các mẫu vừa ghi khi hoàn tác gán nhầm (và thêm lại khi redo).

        profile_write: {profile_id, speaker_name, row_ids, payloads, recording_id, db_path}
        """
        try:
            from core.speaker_profile import get_profile_db
            db = get_profile_db(profile_write.get("db_path"))
            if undo:
                db.remove_sample_ids(profile_write.get("row_ids") or [])
                print(f"[SpeakerProfile] Undo: gỡ {len(profile_write.get('row_ids') or [])} mẫu "
                      f"khỏi hồ sơ '{profile_write.get('speaker_name')}'")
            elif db.writable:
                db.add_samples(profile_write["profile_id"], profile_write.get("payloads") or [])
        except Exception as e:
            print(f"[SpeakerProfile] revert profile write failed: {e}")
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 12, 12, 12)

        # 1. Configuration Group (Collapsible Custom)
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(0)

        # Header (Triangle + Label)
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        
        self.btn_toggle_config = QToolButton()
        self.btn_toggle_config.setArrowType(Qt.ArrowType.DownArrow)
        self.btn_toggle_config.setStyleSheet(f"""
            QToolButton {{
                border: none;
                background: transparent;
                color: {COLORS['text_primary']};
                max-width: 12px;
                max-height: 12px;
            }}
            QToolButton:hover {{
                background: {COLORS['bg_card']};
                border-radius: 2px;
            }}
        """)
        self.btn_toggle_config.clicked.connect(self.toggle_config)
        
        self.label_config_header = QLabel("Cấu hình")
        self.label_config_header.setStyleSheet(f"font-weight: bold; color: {COLORS['text_primary']};")
        self.label_config_header.mousePressEvent = self.on_header_click
        
        header_layout.addWidget(self.btn_toggle_config)
        header_layout.addWidget(self.label_config_header)
        header_layout.addStretch()
        
        # Nút Thông tin nhỏ
        self.btn_about = QPushButton("ⓘ")
        self.btn_about.setFixedSize(20, 20)
        self.btn_about.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {COLORS['text_secondary']};
                border: 1px solid {COLORS['border']};
                border-radius: 10px;
                font-size: 12px;
                font-weight: bold;
                padding: 0px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['accent']};
                color: white;
                border-color: {COLORS['accent']};
            }}
        """)
        self.btn_about.setToolTip("Thông tin phần mềm")
        self.btn_about.clicked.connect(self.show_about_dialog)
        header_layout.addWidget(self.btn_about)
        
        config_layout.addWidget(header_widget)
        
        # Content Frame
        self.config_content = QFrame()
        self.config_content.setVisible(True)
        self.config_content.setStyleSheet(f"""
            QFrame {{
                border: 1px solid {COLORS['border']};
                border-radius: 6px;
                background-color: transparent;
                margin-top: 4px;
            }}
            QLabel {{
                color: {COLORS['text_secondary']};
                border: none;
            }}
            QComboBox {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 4px;
            }}
            QComboBox::drop-down {{
                border: none;
            }}
            QComboBox QAbstractItemView {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                selection-background-color: {COLORS['accent']};
            }}
            {qss_checkbox()}
        """)

        form_config = QFormLayout(self.config_content)
        form_config.setSpacing(2)
        form_config.setContentsMargins(8, 4, 8, 4)

        self.btn_device_calibration = QPushButton("Tối ưu")
        self.btn_device_calibration.setToolTip(
            "Kiểm tra CPU/GPU và chạy file mẫu 10 phút để tối ưu thiết bị."
        )
        self.btn_device_calibration.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                font-size: 11px;
                padding: 4px 10px;
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['bg_card']};
                border-color: {COLORS['accent']};
            }}
            QPushButton:disabled {{
                color: {COLORS['text_secondary']};
                border-color: {COLORS['border']};
            }}
        """)
        self.btn_device_calibration.clicked.connect(self.start_device_calibration_detect)
        self.label_device_accel = QLabel("CPU-only")
        self.label_device_accel.setStyleSheet(f"color: {COLORS['text_secondary']}; padding-bottom: 4px;")
        accel_layout = QHBoxLayout()
        accel_layout.addWidget(self.label_device_accel, stretch=1)
        accel_layout.addWidget(self.btn_device_calibration)
        form_config.addRow("Tối ưu:", accel_layout)

        # Model Selection
        self.combo_model = QComboBox()
        self.combo_model.addItem("hynt/Zipformer-30M (nhanh)", "zipformer-30m-rnnt-6000h")
        self.combo_model.addItem("Zipformer-Vi 2025 (68M)", "sherpa-onnx-zipformer-vi-2025-04-20")
        self.combo_model.addItem("ROVER (chậm, chính xác)", "rover-voting")
        form_config.addRow("Model:", self.combo_model)
        
        # CPU Threads
        from core.config import ALLOWED_THREADS, DEFAULT_THREADS
        self.slider_threads = QSlider(Qt.Orientation.Horizontal)
        self.slider_threads.setRange(1, ALLOWED_THREADS)
        self.slider_threads.setValue(DEFAULT_THREADS)
        self.slider_threads.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: 1px solid {COLORS['border']};
                height: 6px;
                background: {COLORS['bg_dark']};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {COLORS['accent']};
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }}
            QSlider::sub-page:horizontal {{
                background: {COLORS['accent']};
                border-radius: 3px;
            }}
        """)
        self.label_threads = QLabel("4")
        self.label_threads.setStyleSheet(f"color: {COLORS['text_primary']}; min-width: 20px; padding-bottom: 4px;")
        self.slider_threads.valueChanged.connect(self.on_threads_changed)
        
        threads_layout = QHBoxLayout()
        threads_layout.addWidget(self.slider_threads)
        threads_layout.addWidget(self.label_threads)
        form_config.addRow("Số luồng CPU:", threads_layout)

        # Punctuation Confidence Slider
        self.slider_punct_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_punct_conf.setRange(1, 10)
        self.slider_punct_conf.setValue(7)
        self.slider_punct_conf.setEnabled(True)
        self.slider_punct_conf.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: 1px solid {COLORS['border']};
                height: 6px;
                background: {COLORS['bg_dark']};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {COLORS['accent']};
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }}
            QSlider::sub-page:horizontal {{
                background: {COLORS['accent']};
                border-radius: 3px;
            }}
        """)
        self.label_punct_conf = QLabel("Cân bằng")
        self.label_punct_conf.setStyleSheet(f"color: {COLORS['text_secondary']}; min-width: 30px; padding-bottom: 4px;")
        self.slider_punct_conf.valueChanged.connect(self.on_punct_conf_changed)
        
        punct_conf_layout = QHBoxLayout()
        punct_conf_layout.addWidget(self.slider_punct_conf)
        punct_conf_layout.addWidget(self.label_punct_conf)
        form_config.addRow("Mức độ thêm dấu:", punct_conf_layout)
        
        # Casing Confidence Slider
        self.slider_case_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_case_conf.setRange(1, 10)
        self.slider_case_conf.setValue(3)
        self.slider_case_conf.setEnabled(True)
        self.slider_case_conf.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: 1px solid {COLORS['border']};
                height: 6px;
                background: {COLORS['bg_dark']};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {COLORS['accent']};
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }}
            QSlider::sub-page:horizontal {{
                background: {COLORS['accent']};
                border-radius: 3px;
            }}
        """)
        self.label_case_conf = QLabel("Ít")
        self.label_case_conf.setStyleSheet(f"color: {COLORS['text_secondary']}; min-width: 30px; padding-bottom: 4px;")
        self.slider_case_conf.valueChanged.connect(self.on_case_conf_changed)
        
        case_conf_layout = QHBoxLayout()
        case_conf_layout.addWidget(self.slider_case_conf)
        case_conf_layout.addWidget(self.label_case_conf)
        form_config.addRow("Mức độ tự viết hoa:", case_conf_layout)
        

        # Speaker Diarization
        # Style dùng chung cho các nút nhỏ trong nhóm người nói
        speaker_btn_style = f"""
            QPushButton {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                font-size: 11px;
                padding: 4px 8px;
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                border-color: {COLORS['accent']};
            }}
            QPushButton:disabled {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_secondary']};
                border-color: {COLORS['border']};
            }}
        """

        self.check_speaker_diarization = QCheckBox("Phân tách người nói (nếu biết và chỉ định trước số người nói, kết quả sẽ chính xác hơn)")
        self.check_speaker_diarization.setChecked(False)
        self.check_speaker_diarization.setEnabled(DIARIZATION_AVAILABLE)
        self.check_speaker_diarization.setToolTip("Tự động phân biệt các Người nói khác nhau trong file âm thanh")
        self.check_speaker_diarization.stateChanged.connect(self.on_speaker_diarization_changed)

        # Quản lý hồ sơ giọng nói đã lưu (speakers.db) — đặt cùng hàng checkbox,
        # đẩy hẳn sang phải để khỏi chìm dưới cùng (yêu cầu UX)
        self.btn_speaker_profiles = QPushButton("👤 Hồ sơ")
        self.btn_speaker_profiles.setStyleSheet(speaker_btn_style)
        self.btn_speaker_profiles.setToolTip(
            "Hồ sơ giọng nói đã lưu (speakers.db):\n"
            "• Xem/đổi tên/xóa người nói đã nhớ giọng\n"
            "• Xuất speakers.db sang máy hoặc thư mục khác")
        self.btn_speaker_profiles.clicked.connect(self.open_speaker_profiles)

        # Nút lệnh: nhận diện tên người nói hiện tại theo hồ sơ đã lưu
        self.btn_apply_profiles = QPushButton("🔗 Nhận diện tên")
        self.btn_apply_profiles.setStyleSheet(speaker_btn_style)
        self.btn_apply_profiles.setToolTip(
            "So khớp Người nói 1/2/3 hiện tại với hồ sơ giọng đã lưu trong speakers.db\n"
            "và điền tên cho những người khớp chắc (ngưỡng + khoảng cách với người\n"
            "thứ hai). Dùng sau khi phân đoạn lại hoặc mở file cũ.")
        self.btn_apply_profiles.clicked.connect(self.apply_speaker_profiles)

        diarization_row = QHBoxLayout()
        diarization_row.addWidget(self.check_speaker_diarization, stretch=1)
        diarization_row.addWidget(self.btn_speaker_profiles)
        diarization_row.addWidget(self.btn_apply_profiles)
        form_config.addRow(diarization_row)
        
        # Number of speakers
        self.spin_num_speakers = QComboBox()
        self.spin_num_speakers.addItems(["Không rõ (tự động)", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"])
        self.spin_num_speakers.setCurrentIndex(0)
        self.spin_num_speakers.setEnabled(False)
        self.spin_num_speakers.setToolTip("Số lượng Người nói dự kiến trong file âm thanh")
        
        self.check_show_speaker_labels = QCheckBox("Hiện phân tách Người nói")
        self.check_show_speaker_labels.setChecked(True)
        self.check_show_speaker_labels.setEnabled(False)
        self.check_show_speaker_labels.setToolTip("Hiển thị các dòng phân tách Người nói trong kết quả")
        self.check_show_speaker_labels.stateChanged.connect(self.on_show_speaker_labels_changed)
        
        speaker_settings_layout = QHBoxLayout()
        speaker_settings_layout.addWidget(self.spin_num_speakers)
        speaker_settings_layout.addSpacing(20)
        speaker_settings_layout.addWidget(self.check_show_speaker_labels)
        speaker_settings_layout.addStretch()
        
        form_config.addRow("  └─ Số Người nói:", speaker_settings_layout)
        
        # Diarization threshold — hidden from user, kept as internal default
        # Threshold only used by ResNet34 (AHC clustering), Senko uses auto-tune
        self.slider_diarization_threshold = QSlider(Qt.Orientation.Horizontal)
        self.slider_diarization_threshold.setRange(10, 150)
        self.slider_diarization_threshold.setValue(70)
        self.slider_diarization_threshold.setVisible(False)
        self.label_diarization_threshold = QLabel("0.70")
        self.label_diarization_threshold.setVisible(False)
        self.threshold_row_widget = QWidget()
        self.threshold_row_widget.setVisible(False)
        
        # Model embedding extraction + Rerun button
        embedding_layout = QHBoxLayout()
        
        self.combo_speaker_model = QComboBox()
        self.combo_speaker_model.addItem("Pyannote Community-1 (ResNet34+PLDA+VBx - Chậm, chính xác)", "community1_pure_ort")
        self.combo_speaker_model.addItem("Senko CAM++ (Optimized - Nhanh)", "senko_campp_optimized")
        self.combo_speaker_model.addItem("Senko CAM++ (Tiết kiệm RAM)", "senko_campp")
        self.combo_speaker_model.setCurrentIndex(0)
        self.combo_speaker_model.setEnabled(False)
        self.combo_speaker_model.setToolTip(
            "Chọn model phân đoạn người nói:\n"
            "• Community-1: Chính xác nhất, chậm nhất\n"
            "• Senko Optimized: Nhanh gấp 6-7x, tốn thêm ~200MB RAM\n"
            "• Senko Tiết kiệm RAM: Nhanh gấp 3x, tiết kiệm RAM hơn"
        )
        self.combo_speaker_model.currentIndexChanged.connect(self.on_speaker_model_changed)
        
        self.btn_rerun_diarization = QPushButton("Phân đoạn lại")
        self.btn_rerun_diarization.setStyleSheet(speaker_btn_style)
        self.btn_rerun_diarization.setEnabled(False)
        self.btn_rerun_diarization.clicked.connect(self.rerun_speaker_diarization)

        embedding_layout.addWidget(self.combo_speaker_model, stretch=1)
        embedding_layout.addWidget(self.btn_rerun_diarization)

        form_config.addRow("  └─ Model embedding:", embedding_layout)

        # Overlap separation (2 người nói cùng lúc)
        self.check_overlap_separation = QCheckBox(
            "Tách giọng khi nhiều người nói chen lẫn nhau (chạy chậm hơn)")
        self.check_overlap_separation.setChecked(False)
        self.check_overlap_separation.setEnabled(False)
        self.check_overlap_separation.setToolTip(
            "Phát hiện các đoạn có 2 người nói cùng lúc và tách riêng giọng của mỗi\n"
            "người để ASR riêng. Kết quả: mỗi người có transcript riêng trong vùng\n"
            "overlap, khi phát lại UI highlight đồng thời cả 2 dòng text.\n\n"
            "Yêu cầu: Pyannote Community-1 hoặc Senko CAM++ (đã hỗ trợ).\n"
            "Chi phí: Conv-TasNet chạy thêm trên các vùng overlap (~0.2s/1s overlap).\n"
            "File 1 giờ có 5% overlap → thêm ~30s xử lý."
        )
        self.check_overlap_separation.stateChanged.connect(self.on_overlap_separation_changed)
        form_config.addRow("  └─", self.check_overlap_separation)

        # Merge short speaker islands
        # NaturalTurn luôn bật — merge_short_speaker luôn True, không cần UI

        # RMS Normalize Option
        self.check_rms_normalize = QCheckBox("Chuẩn hóa âm lượng từng đoạn (RMS)")
        self.check_rms_normalize.setChecked(False)
        self.check_rms_normalize.setToolTip(
            "Cân bằng âm lượng giữa các đoạn nói (đoạn to giảm, đoạn nhỏ tăng).\n"
            "• Bật: Phù hợp khi âm lượng không đều (micro xa/gần, nhiều người nói)\n"
            "• Tắt: Giữ nguyên âm lượng gốc, phù hợp khi thu âm đã chuẩn"
        )
        form_config.addRow(self.check_rms_normalize)

        # Bypass VAD Option (cho audio cực kỳ khó nghe)
        self.check_bypass_vad = QCheckBox("Audio cực kỳ khó nghe (có thể làm giảm độ chính xác nếu Audio tốt)")
        self.check_bypass_vad.setChecked(False)
        self.check_bypass_vad.setToolTip(
            "Bỏ qua bước phát hiện giọng nói (VAD) và transcribe toàn bộ audio.\n"
            "• Chỉ bật khi VAD bỏ sót quá nhiều giọng nói (giọng xa mic, qua điện thoại, có nhiễu nền)\n"
            "• Khi bật: thời gian xử lý có thể tăng 5-20 lần do phải chạy ASR trên toàn bộ file\n"
            "• Tắt: Mặc định, dùng VAD để bỏ silence trước khi ASR (nhanh hơn)"
        )
        form_config.addRow(self.check_bypass_vad)

        # Save RAM Option
        self.check_save_ram = QCheckBox("Tiết kiệm RAM (unload model sau mỗi bước)")
        self.check_save_ram.setChecked(True)  # Mặc định bật cho desktop
        self.check_save_ram.setToolTip(
            "Khi bật, các model sẽ được giải phóng khỏi bộ nhớ sau mỗi bước xử lý.\n"
            "• Bật: Giảm ~30-50% RAM, nhưng chậm hơn khi xử lý file tiếp theo\n"
            "• Tắt: Giữ model trong RAM, xử lý file tiếp theo nhanh hơn"
        )
        self.check_save_ram.stateChanged.connect(self._on_save_ram_changed)
        form_config.addRow(self.check_save_ram)
        self._refresh_save_ram_state()


        config_layout.addWidget(self.config_content)

        # Disable scroll wheel trên tất cả config widgets (tránh thay đổi nhầm)
        class _NoScrollFilter(QObject):
            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Wheel:
                    event.ignore()
                    return True
                return False
        self._no_scroll = _NoScrollFilter(self)
        for w in self.config_content.findChildren((QSlider, QComboBox)):
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            w.installEventFilter(self._no_scroll)

        layout.addWidget(self.config_container)

        # 2. File Selection + Action Area
        file_action_layout = QHBoxLayout()
        file_action_layout.setSpacing(8)
        
        self.drop_label = DragDropLabel(self)
        self.drop_label.fileDropped.connect(self.set_file)
        self.drop_label.clicked.connect(self.open_file_dialog)
        file_action_layout.addWidget(self.drop_label, stretch=80)
        
        # Layout cho 3 nút bên phải
        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(8)
        
        self.btn_process = QPushButton("🚀 Xử lý")
        self.btn_process.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['accent']};
                color: white;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
                border-radius: 6px;
                border: none;
                min-height: 36px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['accent_hover']};
            }}
            QPushButton:disabled {{
                background-color: {COLORS['border']};
                color: {COLORS['text_secondary']};
            }}
        """)
        self.btn_process.clicked.connect(self.start_transcription)
        self.btn_process.setEnabled(False)
        buttons_layout.addWidget(self.btn_process, stretch=1)
        
        # Nút Lưu kết quả JSON
        self.btn_save_json = QPushButton("💾 Lưu JSON")
        self.btn_save_json.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['success']};
                color: white;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
                border-radius: 6px;
                border: none;
                min-height: 36px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['success']};
            }}
            QPushButton:disabled {{
                background-color: {COLORS['border']};
                color: {COLORS['text_secondary']};
            }}
        """)
        self.btn_save_json.clicked.connect(self.save_asr_json)
        self.btn_save_json.setEnabled(False)
        self.btn_save_json.setToolTip("Lưu kết quả ASR vào file JSON")
        buttons_layout.addWidget(self.btn_save_json, stretch=1)
        
        # Nút Copy text
        self.btn_copy_text = QPushButton("📋 Copy text")
        self.btn_copy_text.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
                border-radius: 6px;
                border: 1px solid {COLORS['border']};
                min-height: 36px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['border']};
            }}
            QPushButton:disabled {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_secondary']};
                border-color: {COLORS['border']};
            }}
        """)
        self.btn_copy_text.clicked.connect(self.copy_text_to_clipboard)
        self.btn_copy_text.setEnabled(False)
        self.btn_copy_text.setToolTip("Sao chép toàn bộ nội dung văn bản")
        buttons_layout.addWidget(self.btn_copy_text, stretch=1)
        
        file_action_layout.addLayout(buttons_layout, stretch=20)
        
        layout.addLayout(file_action_layout)

        # 3. Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Đang chờ tập tin...")
        self.progress_bar.setMaximumHeight(20)
        self.progress_bar.setStyleSheet(f"""
            QProgressBar {{
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                text-align: center;
                color: {COLORS['text_primary']};
                background-color: {COLORS['bg_card']};
                font-size: 12px;
                min-height: 16px;
                max-height: 20px;
            }}
            QProgressBar::chunk {{
                background-color: {COLORS['accent']};
                border-radius: 3px;
            }}
        """)
        layout.addWidget(self.progress_bar)

        # 4. Output Area with Tabs
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                background-color: {COLORS['bg_input']};
            }}
            QTabBar::tab {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_secondary']};
                padding: 6px 12px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                font-size: 12px;
            }}
            QTabBar::tab:selected {{
                background-color: {COLORS['accent']};
                color: white;
            }}
            QTabBar::tab:hover:!selected {{
                background-color: {COLORS['border']};
                color: {COLORS['text_primary']};
            }}
        """)
        
        # Tab 1: Nội dung
        self.text_output = ClickableTextEdit()
        self.text_output.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                font-size: 14px;
                border: none;
                padding: 8px;
                line-height: 1.6;
            }}
        """)
        self.text_output.setPlaceholderText("Kết quả văn bản sau khi bổ sung dấu sẽ hiển thị ở đây...")
        self.text_output.sentenceClicked.connect(self.seek_to_sentence)
        self.text_output.speakerLabelClicked.connect(self.on_speaker_label_clicked)
        self.text_output.splitSpeakerRequested.connect(self.on_split_speaker_requested)
        self.text_output.mergeSpeakerRequested.connect(self.on_merge_speaker_requested)
        self.tab_widget.addTab(self.text_output, "📝 Nội dung")
        
        # Tab 2: Người nói
        self.text_speaker_raw_output = QTextEdit()
        self.text_speaker_raw_output.setReadOnly(True)
        self.text_speaker_raw_output.setPlaceholderText("Kết quả phân tách Người nói thô sẽ hiển thị ở đây...")
        self.text_speaker_raw_output.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                font-size: 13px;
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 8px;
                line-height: 1.4;
                font-family: Consolas, monospace;
            }}
        """)
        self.tab_widget.addTab(self.text_speaker_raw_output, "👥 Người nói")
        
        layout.addWidget(self.tab_widget)
        
        # 6. Search Widget in Tab Corner
        self.search_widget = SearchWidget()
        self.search_widget.searchRequested.connect(self.perform_search)
        self.search_widget.nextRequested.connect(lambda: self.navigate_search(1))
        self.search_widget.prevRequested.connect(lambda: self.navigate_search(-1))
        self.search_widget.closed.connect(self.clear_search)
        self.search_widget.set_input_width(250)  # Make search input wider for long words
        self.tab_widget.setCornerWidget(self.search_widget, Qt.Corner.TopRightCorner)
        
        # 5. Player Controls
        self.player_container = QWidget()
        self.player_container.setStyleSheet(f"background-color: {COLORS['bg_card']}; border-radius: 4px;")
        self.player_layout = QHBoxLayout(self.player_container)
        self.player_layout.setContentsMargins(6, 0, 6, 0)
        self.player_layout.setSpacing(4)
        
        self.btn_play = QPushButton()
        self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_play.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['accent']};
                border-radius: 3px;
                padding: 2px;
                min-width: 20px;
                min-height: 20px;
                max-width: 20px;
                max-height: 20px;
            }}
            QPushButton:hover {{
                background-color: {COLORS['accent_hover']};
            }}
        """)
        self.btn_play.clicked.connect(self.toggle_playback)
        self.player_layout.addWidget(self.btn_play)
        
        self.slider_seek = QSlider(Qt.Orientation.Horizontal)
        self.slider_seek.setRange(0, 0)
        self.slider_seek.sliderMoved.connect(self.set_position)
        self.slider_seek.sliderReleased.connect(self._on_slider_released)
        self.slider_seek.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: 1px solid {COLORS['border']};
                height: 4px;
                background: {COLORS['bg_dark']};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {COLORS['accent']};
                width: 10px;
                margin: -3px 0;
                border-radius: 5px;
            }}
        """)
        self.player_layout.addWidget(self.slider_seek)
        
        self.label_time = QLabel("00:00 / 00:00")
        self.label_time.setStyleSheet(f"color: {COLORS['text_primary']}; font-family: monospace; font-size: 11px;")
        self.player_layout.addWidget(self.label_time)
        
        layout.addWidget(self.player_container)
        self.player_container.setVisible(False)

    # Configuration Methods
    def toggle_config(self):
        is_visible = self.config_content.isVisible()
        self.config_content.setVisible(not is_visible)
        if not is_visible:
            self.btn_toggle_config.setArrowType(Qt.ArrowType.DownArrow)
        else:
            self.btn_toggle_config.setArrowType(Qt.ArrowType.RightArrow)

    def on_header_click(self, event):
        self.toggle_config()

    def show_about_dialog(self):
        if self.main_window:
            self.main_window.show_about_dialog()

    def on_threads_changed(self, value):
        self.label_threads.setText(str(value))

    def on_diarization_threshold_changed(self, value):
        """Kept for compatibility — threshold hidden from user."""
        pass

    def on_speaker_model_changed(self, index):
        """Update when speaker model changes. Threshold always hidden."""
        from core.speaker_diarization import SpeakerDiarizer
        model_id = self.combo_speaker_model.currentData()
        default_threshold = SpeakerDiarizer.get_default_threshold(model_id)
        self.slider_diarization_threshold.setValue(int(default_threshold * 100))

    def on_speaker_diarization_changed(self, state):
        is_checked = (state == Qt.CheckState.Checked.value or state == 2)
        self.spin_num_speakers.setEnabled(is_checked)
        self.combo_speaker_model.setEnabled(is_checked)
        self.check_show_speaker_labels.setEnabled(is_checked)
        self.check_overlap_separation.setEnabled(is_checked)
        self.btn_rerun_diarization.setEnabled(is_checked and bool(self.segments))

    def on_overlap_separation_changed(self, state):
        pass

    def on_show_speaker_labels_changed(self, state):
        self.render_text_content(immediate=True)
        self._do_render()

    def on_punct_conf_changed(self, value):
        labels = {1: "Rất ít", 3: "Ít", 5: "Vừa", 7: "Nhiều", 10: "Rất nhiều"}
        label = labels.get(value, str(value))
        self.label_punct_conf.setText(label)

    def on_case_conf_changed(self, value):
        labels = {1: "Rất ít", 3: "Ít", 5: "Vừa", 7: "Nhiều", 10: "Rất nhiều"}
        label = labels.get(value, str(value))
        self.label_case_conf.setText(label)

    def _get_playback_path(self, file_path):
        """Convert non-WAV files to temp WAV for accurate QMediaPlayer seeking.
        MP3/M4A seeking is frame-based and inaccurate. WAV seeking is sample-exact.
        Uses ffmpeg subprocess (no pydub, no RAM spike for long audio)."""
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext == '.wav':
            return file_path

        if file_path in self._playback_cache:
            cached_path = self._playback_cache[file_path]
            if os.path.exists(cached_path):
                print(f"[_get_playback_path] Using cached WAV for {file_ext}: {cached_path}")
                return cached_path

        try:
            import tempfile, subprocess

            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False, prefix='asr_playback_')
            temp_path = temp_file.name
            temp_file.close()

            # Find ffmpeg
            from core.asr_engine import _find_ffmpeg
            ffmpeg = _find_ffmpeg()
            if not ffmpeg:
                raise FileNotFoundError("ffmpeg not found")

            # Convert via ffmpeg subprocess — streams to disk, no RAM spike
            cmd = [
                ffmpeg, "-i", file_path,
                "-vn",
                "-c:a", "pcm_s16le",
                "-loglevel", "quiet",
                "-y",
                temp_path,
            ]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            subprocess.run(cmd, check=True, creationflags=creationflags)

            self._playback_cache[file_path] = temp_path
            print(f"[_get_playback_path] Converted {file_ext} -> WAV via ffmpeg: {temp_path}")
            return temp_path
        except Exception as e:
            print(f"[_get_playback_path] Failed to convert: {e}")
            return file_path

    def cleanup_temp_files(self):
        """Dừng nhạc, nhả file lock, stop convert thread, xoá toàn bộ file temp cũ"""
        self.player.stop()
        self.player.setSource(QUrl())

        # Stop background convert thread nếu đang chạy
        if hasattr(self, '_bg_audio_thread') and self._bg_audio_thread is not None:
            if self._bg_audio_thread.isRunning():
                self._bg_audio_thread.cancel()
                self._bg_audio_thread.wait(3000)  # chờ tối đa 3s
            self._bg_audio_thread = None

        retained_cache = {}
        for orig_path, tmp_path in self._playback_cache.items():
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                    print(f"[Cleanup] Deleted temporary file: {tmp_path}")
                except Exception as e:
                    print(f"[Cleanup] Failed to delete (keeping in queue): {tmp_path} -> {e}")
                    retained_cache[orig_path] = tmp_path
        self._playback_cache = retained_cache

    def set_file(self, file_path):
        self.cleanup_temp_files()

        # Xử lý kéo thả file .asr.json trực tiếp
        if file_path.lower().endswith('.asr.json'):
            self._load_json_file_dropped(file_path)
            return

        valid_extensions = ['.mp3', '.wav', '.m4a', '.flac', '.aac', '.wma', '.ogg', '.opus',
                            '.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.wmv']
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext not in valid_extensions:
            QMessageBox.warning(self.window(), "Định dạng không hỗ trợ",
                f"File '{os.path.basename(file_path)}' không được hỗ trợ.")
            return
        
        self.selected_file = file_path
        self.drop_label.setFileText(os.path.basename(file_path))
        self.btn_process.setEnabled(True)
        self.player.stop()
        self.player.setSource(QUrl())
        self.btn_play.setEnabled(False)
        self.slider_seek.setRange(0, 0)
        self.label_time.setText("00:00 / 00:00")
        self.player_container.setVisible(True)
        self.text_output.clear()
        self.btn_rerun_diarization.setEnabled(False)
        self.btn_copy_text.setEnabled(False)
        self.loaded_from_json = False
        
        # Xóa dữ liệu tên Người nói cũ khi chọn file mới
        self.speaker_name_mapping = {}
        self.speaker_colors = {}
        self.block_speaker_names = {}
        self.custom_speaker_names = set()
        
        # Check for existing ASR JSON
        json_path = os.path.splitext(file_path)[0] + '.asr.json'
        if os.path.exists(json_path):
            self.btn_play.setEnabled(False) # Khoá Play
            if hasattr(self.text_output, 'set_clickable'):
                self.text_output.set_clickable(False) # Khoá click tua
            
            # Hiển thị animation loading
            self.current_progress_text = "Vui lòng đợi load thông tin từ JSON..."
            self.progress_bar.setFormat("Vui lòng đợi load thông tin từ JSON...")
            self.start_spinner()
            self.progress_bar.setValue(0)
            from PyQt6.QtWidgets import QApplication
            QApplication.processEvents() # Ép UI render progress bar text thay đổi
            
            thread = FastJSONLoadThread(json_path)
            self._json_load_thread = thread
            thread.progress_updated.connect(lambda p, m, t=thread: self._on_json_load_progress(p, m, t))
            thread.finished_loading.connect(lambda t=thread: self._on_json_load_finished(file_path, t))
            thread.error_occurred.connect(lambda err, t=thread: self._on_json_load_error(err, t))
            thread.start()
            
            # Kích hoạt convert WAV ngầm luôn
            self._bg_audio_thread = BackgroundAudioConvertThread(file_path)
            self._bg_audio_thread.finished_converting.connect(lambda p, t=self._bg_audio_thread: self._on_audio_converted(p, file_path, t))
            self._bg_audio_thread.start()
            return

        if self.segments:
             self.btn_rerun_diarization.setEnabled(self.check_speaker_diarization.isChecked())

        self._bg_audio_thread = BackgroundAudioConvertThread(file_path)
        self._bg_audio_thread.finished_converting.connect(
            lambda p, t=self._bg_audio_thread: self._on_audio_converted(p, file_path, t, show_ready_message=False)
        )
        self._bg_audio_thread.start()
        

    def _on_audio_converted(self, temp_path, original_path, thread=None, show_ready_message=True):
        if thread and thread != getattr(self, '_bg_audio_thread', None):
            thread.deleteLater()
            return
            
        if temp_path != original_path:
            self._playback_cache[original_path] = temp_path
            
        url = QUrl.fromLocalFile(os.path.abspath(temp_path))
        self.player.setSource(url)
        self.player_container.setVisible(True)
        self.btn_play.setEnabled(True)
        if hasattr(self.text_output, 'set_clickable'):
            self.text_output.set_clickable(True) # Mở khoá click tua
            
        if show_ready_message and getattr(self, '_json_load_thread', None) is None:
            self.stop_spinner()
            self.progress_bar.setFormat("✓ Đã tải dữ liệu và âm thanh hoàn chỉnh")
            self.progress_bar.setValue(100)
            
        thread.deleteLater()
        if getattr(self, '_bg_audio_thread', None) == thread:
            self._bg_audio_thread = None

        # Audio 16kHz vừa sẵn sàng (set_file) → chuẩn bị mẫu hồ sơ nền nếu cần
        self._maybe_prepare_profile_samples()

    def _on_json_load_progress(self, percentage, msg, thread=None):
        if thread and thread != getattr(self, '_json_load_thread', None):
            return
        self.current_progress_text = msg
        # Ép format ngay trên progress bar thay vì chỉ chờ spinner
        self.progress_bar.setFormat(f"⠋ {msg}") 
        self.progress_bar.setValue(percentage)

    def _on_json_load_error(self, err_msg, thread=None):
        if thread and thread != getattr(self, '_json_load_thread', None):
            thread.deleteLater()
            return
        self.stop_spinner()
        p_win = None if self.window().isMinimized() or self.window().isHidden() else self.window()
        QMessageBox.critical(p_win, "Lỗi load JSON", f"Không thể đọc file JSON:\n{err_msg}")
        self.progress_bar.setFormat("Lỗi load JSON")
        
    def _load_json_file_dropped(self, json_path):
        """Xử lý khi user kéo thả file .asr.json trực tiếp vào vùng drop."""
        if not os.path.exists(json_path):
            QMessageBox.warning(self.window(), "Không tìm thấy file", f"File không tồn tại:\n{json_path}")
            return

        # Tìm file audio tương ứng (cùng tên, các định dạng phổ biến)
        audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.aac', '.ogg', '.opus',
                            '.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.wmv', '.wma']
        base = json_path
        # Bóc .json rồi .asr → tên gốc
        if base.lower().endswith('.asr.json'):
            base = base[:-len('.asr.json')]
        found_audio = None
        for ext in audio_extensions:
            candidate = base + ext
            if os.path.exists(candidate):
                found_audio = candidate
                break

        if found_audio:
            # Có audio → dùng luôn set_file() với audio, nó sẽ tự phát hiện JSON
            self.set_file(found_audio)
            return

        # Không có audio → báo lỗi, không load
        QMessageBox.warning(
            self.window(), "Không tìm thấy file âm thanh",
            f"Không tìm thấy file âm thanh tương ứng với:\n{os.path.basename(json_path)}\n\n"
            f"Hãy đặt file audio (mp3, wav, m4a...) cùng thư mục với file JSON,\n"
            f"hoặc kéo thả file audio vào trực tiếp."
        )

    def _on_json_load_finished(self, file_path, thread=None):
        if thread is None:
            thread = getattr(self, '_json_load_thread', None)
            
        if not thread:
            return
            
        if thread != getattr(self, '_json_load_thread', None):
            thread.deleteLater()
            return

        self.segments = thread.result_segments
        if thread.result_speaker_mapping:
            self.speaker_name_mapping = thread.result_speaker_mapping
        if getattr(thread, 'result_speaker_colors', None):
            self.speaker_colors = thread.result_speaker_colors
        self.has_speaker_diarization = thread.result_has_speakers
        self.current_highlight_index = -1
        self.current_highlight_partner_index = -1
        self._last_rendered_highlight = -1

        # Hiển thị tab Người nói từ JSON
        spk_text = getattr(thread, 'result_speaker_diarization_text', '')
        if spk_text:
            self.text_speaker_raw_output.setPlainText(spk_text)
        elif self.has_speaker_diarization:
            self.text_speaker_raw_output.setPlainText("Dữ liệu người nói có trong nội dung, nhưng không có thông tin RAW/FINAL.")
        else:
            self.text_speaker_raw_output.setPlainText("Không có dữ liệu phân tách Người nói.")

        # Dọn dẹp an toàn Thread bằng deleteLater()
        thread.deleteLater()
        if getattr(self, '_json_load_thread', None) == thread:
            self._json_load_thread = None
        
        self.loaded_from_json = True
        self.json_saved = True
        self._clear_speaker_edit_history()
            
        self.btn_save_json.setEnabled(True)
        self.btn_copy_text.setEnabled(True)
        
        # Bắt đầu incremental render HTML
        self._start_incremental_render()

    def _start_incremental_render(self):
        self.text_output.clear()
        
        chunks = []
        if getattr(self, 'has_speaker_diarization', False):
            chunks = self._build_speaker_view_chunks()
            if chunks:
                chunks[0] = f"<p style='font-size:14px; line-height:1.6; color:{COLORS['text_primary']}; margin:0;'>" + chunks[0]
                chunks[-1] += "</p>"
        else:
            chunks = self._build_normal_view_chunks()
            if chunks:
                chunks[0] = f"<p style='font-size:14px; line-height:1.3; color:{COLORS['text_primary']};'>" + chunks[0]
                chunks[-1] += "</p>"
            
        self._render_chunks = chunks
        self._render_chunk_idx = 0
        if not hasattr(self, '_incremental_timer'):
            self._incremental_timer = QTimer(self)
            self._incremental_timer.timeout.connect(self._render_next_chunk)
        self._incremental_timer.start(10) # 10ms mỗi batch
    
    def _render_next_chunk(self):
        if not hasattr(self, '_render_chunks') or self._render_chunk_idx >= len(self._render_chunks):
            self._incremental_timer.stop()
            if getattr(self, '_bg_audio_thread', None) is None:
                self.stop_spinner()
                self.progress_bar.setFormat("✓ Đã tải từ JSON")
                self.progress_bar.setValue(100)
            else:
                self.progress_bar.setFormat("✓ Đã tải JSON. Đang chuẩn bị âm thanh chất lượng cao...")
            return
            
        cursor = self.text_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        
        # Batch size để không quá chậm cũng không quá lag
        batch_size = max(5, len(self._render_chunks) // 20)
        
        html_block = ""
        for _ in range(batch_size):
            if self._render_chunk_idx >= len(self._render_chunks):
                break
            html_block += self._render_chunks[self._render_chunk_idx]
            self._render_chunk_idx += 1
            
        cursor.insertHtml(html_block)
        
        # Cập nhật tiến trình (từ 75% -> 100%)
        prog = 75 + int(25 * (self._render_chunk_idx / len(self._render_chunks)))
        self.progress_bar.setValue(prog)

    def _build_normal_view_chunks(self):
        chunks = []
        para_boundaries = set()
        if self.paragraphs:
            sent_idx = 0
            total_para_sentences = 0
            for para in self.paragraphs:
                if sent_idx > 0:
                    para_boundaries.add(sent_idx)
                num_sentences = len(para.get('sentences', []))
                sent_idx += num_sentences
                total_para_sentences += num_sentences
            
            if total_para_sentences != len(self.segments):
                para_boundaries = set()

        for i, seg in enumerate(self.segments):
            chunk_html = f"<a name='seg_{i}'></a>"
            if i in para_boundaries:
                chunk_html += "<br>"
            
            partials = seg.get('partials', [])
            if partials:
                full_text = seg.get('text', '')
                search_pos = 0
                for chunk_idx, partial in enumerate(partials):
                    chunk_text = partial.get('text', '')
                    if not chunk_text:
                        continue
                    chunk_start_pos = full_text.find(chunk_text, search_pos)
                    if chunk_start_pos == -1:
                        chunk_start_pos = search_pos
                    anchor_id = 1000000 + i * 1000 + chunk_idx
                    chunk_html += self._render_text_with_search_highlight(
                        chunk_text, anchor_id, i, chunk_start_pos
                    ) + " "
                    search_pos = chunk_start_pos + len(chunk_text)
            else:
                text = seg.get('text', '')
                anchor_id = 1000000 + i * 1000
                chunk_html += self._render_text_with_search_highlight(
                    text, anchor_id, i, 0
                ) + " "
                
            chunks.append(chunk_html)
            
        return chunks

    def _build_speaker_view_chunks(self):
        chunks = []
        self._block_render_count = 0
        self.merged_speaker_blocks = []
        
        segments_with_idx = [{**seg, 'index': i} for i, seg in enumerate(self.segments)]
        merged_segments = self._merge_speaker_segments(segments_with_idx, max_gap_sec=2.0)
        
        current_speaker = None
        current_blocks = []
        speaker_block_count = 0
        
        def process_blocks():
            nonlocal current_speaker, current_blocks, speaker_block_count
            if not current_blocks:
                return
            block_render_count = getattr(self, '_block_render_count', 0) + 1
            self._block_render_count = block_render_count
            
            block_info = {
                'speaker': current_speaker,
                'sentences': [],
                'start': current_blocks[0].get('start', 0),
                'end': current_blocks[-1].get('end', 0)
            }
            for block in current_blocks:
                block_info['sentences'].extend(block.get('sentences', []))
            self.merged_speaker_blocks.append(block_info)
            block_idx = len(self.merged_speaker_blocks) - 1
            
            speaker_id = current_blocks[0].get('speaker_id', 0) if current_blocks else 0
            speaker_id_str = str(speaker_id)
            
            if speaker_id_str in self.speaker_name_mapping:
                display_name = self.speaker_name_mapping[speaker_id_str]
            else:
                display_name = current_speaker
            display_name_safe = display_name.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

            spk_color = speaker_theme_color(self.speaker_colors.get(speaker_id_str, COLORS['accent']))
            html_content = f"<div style='padding: 4px 10px; background-color: {COLORS['bg_elevated']}; border-left: 3px solid {spk_color}; border-radius: 0 4px 4px 0;'>"

            if self.check_show_speaker_labels.isChecked():
                anchor_style = f"text-decoration:none; color:{spk_color}; cursor:pointer;"
                html_content += f"<div style='font-weight:bold; margin-bottom:2px; font-size:13px;'><a href='spk_{speaker_id_str}_{block_idx}' style='{anchor_style}'>{display_name_safe}</a>:</div>"

            html_content += f"<div style='text-align: justify; line-height:1.6; color:{COLORS['text_primary']};'>"

            for block in current_blocks:
                for sent in block.get('sentences', []):
                    sent_idx = sent.get('index', 0)
                    text = sent.get('text', '').strip()
                    if not text:
                        continue
                    
                    html_content += f"<a name='seg_{sent_idx}'></a>"
                    
                    seg_data = self.segments[sent_idx] if sent_idx < len(self.segments) else None
                    partials = seg_data.get('partials', []) if seg_data else []
                    
                    if partials:
                        full_text = seg_data.get('text', '') if seg_data else ''
                        search_pos = 0
                        for chunk_idx, partial in enumerate(partials):
                            chunk_text = partial.get('text', '')
                            if not chunk_text:
                                continue
                            chunk_start_pos = full_text.find(chunk_text, search_pos)
                            if chunk_start_pos == -1:
                                chunk_start_pos = search_pos
                            anchor_id = 1000000 + sent_idx * 1000 + chunk_idx
                            html_content += self._render_text_with_search_highlight(
                                chunk_text, anchor_id, sent_idx, chunk_start_pos
                            ) + " "
                            search_pos = chunk_start_pos + len(chunk_text)
                    else:
                        anchor_id = 1000000 + sent_idx * 1000
                        html_content += self._render_text_with_search_highlight(
                            text, anchor_id, sent_idx, 0
                        ) + " "
            
            html_content += "</div></div><div style='height:14px;'></div>"
            chunks.append(html_content)

        for seg in merged_segments:
            speaker = seg.get('speaker', '') or 'Chưa gán'
            if speaker != current_speaker:
                speaker_block_count += 1
                process_blocks()
                current_speaker = speaker
                current_blocks = []
            current_blocks.append(seg)

        process_blocks()
        return chunks

    def open_file_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file âm thanh/video hoặc ASR JSON", "",
            "Tất cả định dạng hỗ trợ (*.mp3 *.wav *.m4a *.ogg *.wma *.flac *.aac *.opus *.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv *.asr.json);;"
            "Media Files (*.mp3 *.wav *.m4a *.ogg *.wma *.flac *.aac *.opus *.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv);;"
            "ASR JSON (*.asr.json);;"
            "All Files (*)")
        if file_path:
            self.set_file(file_path)

    def get_config(self):
        slider_val = self.slider_punct_conf.value()
        # Công thức: slider cao → confidence âm → model mạnh mẽ hơn (thêm nhiều dấu hơn)
        # confidence > 0: cộng vào $KEEP → bảo thủ. confidence < 0: trừ $KEEP → mạnh mẽ
        # slider=2: +0.35, slider=5: ~0, slider=7: -0.37, slider=10: -0.8
        confidence = 0.5 - (slider_val - 1) * (1.3 / 9)
        
        case_val = self.slider_case_conf.value()
        # Slider=1 -> -1.5 (rút hoàn toàn viết hoa)
        # Slider=10 -> 0.5 (khuyến khích viết hoa)
        case_confidence = -1.5 + (case_val - 1) * (2.0 / 9)
        
        # Chỉ bypass khi thanh dấu câu = 1 (không muốn thêm dấu)
        # Nếu case=1 nhưng punct>1 vẫn chạy model (case_confidence âm sẽ suppress viết hoa)
        bypass_restorer = (slider_val == 1)

        execution_provider = os.environ.get("ASR_VN_ACCEL", "cpu")
        stage_execution_providers = {}
        try:
            if self.main_window and hasattr(self.main_window, "config"):
                execution_provider = self.main_window.config["FileSettings"].get(
                    "execution_provider", execution_provider
                )
                stage_text = self.main_window.config["FileSettings"].get(
                    "stage_execution_providers", "{}"
                )
                stage_execution_providers = json.loads(stage_text) if stage_text else {}
        except Exception:
            stage_execution_providers = {}
        return {
            "cpu_threads": self.slider_threads.value(),
            "execution_provider": execution_provider,
            "stage_execution_providers": stage_execution_providers,
            "restore_punctuation": True,
            "bypass_restorer": bypass_restorer,
            "punctuation_confidence": confidence,
            "case_confidence": case_confidence,
            "speaker_diarization": self.check_speaker_diarization.isChecked() and DIARIZATION_AVAILABLE,
            "overlap_separation": self.check_overlap_separation.isChecked() and self.check_speaker_diarization.isChecked() and DIARIZATION_AVAILABLE,
            "num_speakers": -1 if self.spin_num_speakers.currentIndex() == 0 else int(self.spin_num_speakers.currentText()),
            "speaker_model": self.combo_speaker_model.currentData(),
            "save_ram": self.check_save_ram.isChecked()
            and str(execution_provider or "cpu").lower() in ("cpu", "none", "off"),
            "preprocess_rms_normalize": self.check_rms_normalize.isChecked(),
            "bypass_vad": self.check_bypass_vad.isChecked(),
            "speaker_profiles": self._build_speaker_profile_config(),
            "resample_quality": "soxr_hq",
        }

    def _build_speaker_profile_config(self):
        """Config hồ sơ giọng nói (speakers.db) cho lượt pipeline — opt-in tường minh.

        Chỉ tab File truyền key này vào TranscriberPipeline; web service và các
        luồng khác không truyền → tính năng không bao giờ chạy ở nơi khác.
        """
        sec = {}
        try:
            if self.main_window and hasattr(self.main_window, "config"):
                sec = self.main_window.config.get("Speakers", {}) or {}
        except Exception:
            sec = {}

        def _bool(key, default):
            return str(sec.get(key, str(default))).strip().lower() in ("1", "true", "yes", "on")

        if not _bool("enabled", True):
            return None
        try:
            threshold = float(sec.get("match_threshold", 0.55))
            margin = float(sec.get("match_margin", 0.05))
        except (TypeError, ValueError):
            threshold, margin = 0.55, 0.05
        rec_id = None
        try:
            from core.speaker_enroll import compute_recording_id
            rec_id = compute_recording_id(self.selected_file)
            # Lưu index recording_id → file gốc để dialog Hồ sơ nghe lại mẫu
            if rec_id:
                remember_recording_file(rec_id, os.path.abspath(self.selected_file))
        except Exception:
            rec_id = None
        return {
            "enabled": True,
            "db_path": sec.get("db_path", "data/speakers.db"),
            "auto_label": _bool("auto_label", False),
            "match_threshold": threshold,
            "match_margin": margin,
            "recording_id": rec_id,
        }

    def _set_execution_provider(self, value, stage_execution_providers=None):
        value = value or "cpu"
        if self.main_window and hasattr(self.main_window, "config"):
            if "FileSettings" not in self.main_window.config:
                self.main_window.config["FileSettings"] = {}
            self.main_window.config["FileSettings"]["execution_provider"] = value
            if stage_execution_providers is not None:
                self.main_window.config["FileSettings"]["stage_execution_providers"] = json.dumps(
                    stage_execution_providers,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            if hasattr(self.main_window, "save_config"):
                self.main_window.save_config()
        if hasattr(self, "label_device_accel"):
            self.label_device_accel.setText("GPU auto" if value == "auto" else "CPU-only")
        self._refresh_save_ram_state()

    def _refresh_save_ram_state(self):
        if not hasattr(self, "check_save_ram"):
            return
        is_gpu_auto = str(self._current_execution_provider() or "cpu").lower() == "auto"
        self.check_save_ram.setEnabled(not is_gpu_auto)
        if is_gpu_auto:
            self.check_save_ram.setToolTip(
                "Chỉ áp dụng khi chạy CPU-only.\n"
                "Khi dùng GPU auto, ứng dụng giữ cấu hình GPU/FP32 để tránh chậm hơn."
            )
        else:
            self.check_save_ram.setToolTip(
                "Khi bật, các model sẽ được giải phóng khỏi bộ nhớ sau mỗi bước xử lý.\n"
                "Chỉ áp dụng ở chế độ CPU-only.\n"
                "- Bật: giảm RAM, nhưng chậm hơn khi xử lý file tiếp theo\n"
                "- Tắt: giữ model trong RAM, xử lý file tiếp theo nhanh hơn"
            )

    def _current_execution_provider(self):
        try:
            if self.main_window and hasattr(self.main_window, "config"):
                return self.main_window.config["FileSettings"].get("execution_provider", "cpu")
        except Exception:
            pass
        return "cpu"

    def _current_stage_execution_providers(self):
        try:
            if self.main_window and hasattr(self.main_window, "config"):
                raw = self.main_window.config["FileSettings"].get("stage_execution_providers", "{}")
                return json.loads(raw) if raw else {}
        except Exception:
            pass
        return {}

    def _has_gpu_auto_config(self):
        if str(self._current_execution_provider() or "cpu").lower() == "auto":
            return True
        return any(str(v).lower() == "auto" for v in self._current_stage_execution_providers().values())

    def _calibration_mode_choice(self):
        is_gpu_auto = str(self._current_execution_provider() or "cpu").lower() == "auto"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Tối ưu thiết bị")
        if is_gpu_auto:
            box.setText(
                "Thiết bị hiện đang dùng GPU Auto theo kết quả tối ưu đã lưu.\n\n"
                "Bạn muốn làm gì?"
            )
        else:
            box.setText(
                "Thiết bị hiện đang dùng CPU-only, nhưng vẫn còn kết quả tối ưu GPU đã lưu.\n\n"
                "Bạn muốn làm gì?"
            )
        rerun_btn = box.addButton("Tối ưu lại", QMessageBox.ButtonRole.AcceptRole)
        mode_btn = box.addButton(
            "Chuyển CPU-only" if is_gpu_auto else "Dùng GPU auto",
            QMessageBox.ButtonRole.ActionRole,
        )
        cancel_btn = box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(rerun_btn)
        box.setStyleSheet(f"""
            QMessageBox {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
            }}
            QMessageBox QLabel {{
                color: {COLORS['text_primary']};
                background: transparent;
            }}
            QMessageBox QPushButton {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 6px 16px;
                min-width: 88px;
            }}
            QMessageBox QPushButton:hover {{
                background-color: {COLORS['accent']};
                color: white;
                border-color: {COLORS['accent']};
            }}
        """)
        box.exec()
        clicked = box.clickedButton()
        if clicked == mode_btn:
            return "cpu" if is_gpu_auto else "gpu"
        if clicked == rerun_btn:
            return "rerun"
        if clicked == cancel_btn:
            return "cancel"
        return "cancel"

    def start_device_calibration_detect(self):
        if self.transcriber and self.transcriber.isRunning():
            self._calibration_info("Đang xử lý file. Vui lòng đợi xong rồi chạy tối ưu thiết bị.")
            return
        if self._has_gpu_auto_config():
            choice = self._calibration_mode_choice()
            if choice == "cpu":
                self._set_execution_provider("cpu")
                self.label_device_accel.setText("CPU-only")
                self._calibration_info(
                    "Đã chuyển sang CPU-only. Kết quả tối ưu GPU vẫn được giữ lại để bật lại khi cần."
                )
                return
            if choice == "gpu":
                self._set_execution_provider("auto")
                self.label_device_accel.setText("GPU auto")
                self._calibration_info("Đã chuyển sang GPU auto theo kết quả tối ưu đã lưu.")
                return
            if choice != "rerun":
                return
        self.btn_device_calibration.setEnabled(False)
        self.label_device_accel.setText("Đang kiểm tra phần cứng...")
        self._device_calibration_thread = DeviceCalibrationThread(
            "detect",
            model_name=self.combo_model.currentData(),
            speaker_model=self.combo_speaker_model.currentData(),
            cpu_threads=self.slider_threads.value(),
            parent=self,
        )
        self._device_calibration_thread.finished_calibration.connect(self._on_device_calibration_detected)
        self._device_calibration_thread.error_occurred.connect(self._on_device_calibration_error)
        self._device_calibration_thread.start()

    def _hardware_message(self, status):
        ram = status.get("ram") or {}
        ram_text = ""
        if ram.get("total_mb"):
            ram_text = f"\nRAM: {ram.get('available_mb', '?')} / {ram.get('total_mb')} MB khả dụng/tổng"
        return f"{status.get('hardware_summary', 'Không đọc được thông tin phần cứng')}{ram_text}"

    def _gpu_models_download_hint(self, gpu_models):
        if not gpu_models or gpu_models.get("installed"):
            return ""
        missing = gpu_models.get("missing_paths") or gpu_models.get("expected_paths") or []
        expected = []
        for item in missing:
            path = item.get("display_path") or item.get("relative_path") or ""
            if path:
                expected.append(path)
        expected_text = "\n".join(f"- {path}" for path in expected)
        if expected_text:
            expected_text = "\nSau khi giải nén phải có:\n" + expected_text
        return (
            f"\n\nHãy tải thêm: {gpu_models.get('zip_name') or 'gpu-models-win64-<version>.zip'}"
            "\nGiải nén vào thư mục gốc của ứng dụng."
            + expected_text
        )

    def _calibration_message_box(self, icon, title, text, buttons=None, default_button=None):
        box = QMessageBox(self)
        box.setIcon(icon)
        box.setWindowTitle(title)
        box.setText(text)
        box.setStyleSheet(f"""
            QMessageBox {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
            }}
            QMessageBox QLabel {{
                color: {COLORS['text_primary']};
                background: transparent;
            }}
            QMessageBox QPushButton {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 6px 16px;
                min-width: 72px;
            }}
            QMessageBox QPushButton:hover {{
                background-color: {COLORS['accent']};
                color: white;
                border-color: {COLORS['accent']};
            }}
        """)
        if buttons is None:
            buttons = QMessageBox.StandardButton.Ok
        box.setStandardButtons(buttons)
        if default_button is not None:
            box.setDefaultButton(default_button)
        return box.exec()

    def _calibration_info(self, text):
        return self._calibration_message_box(
            QMessageBox.Icon.Information,
            "Tối ưu thiết bị",
            text,
        )

    def _calibration_warning(self, text):
        return self._calibration_message_box(
            QMessageBox.Icon.Warning,
            "Tối ưu thiết bị",
            text,
        )

    def _calibration_question(self, text):
        return self._calibration_message_box(
            QMessageBox.Icon.Question,
            "Tối ưu thiết bị",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )

    def _on_device_calibration_detected(self, status):
        addon = status.get("recommended_addon") or {}
        gpu_models = status.get("recommended_gpu_models") or {}
        if addon and not addon.get("installed") and not status.get("provider_ready"):
            self._set_execution_provider("cpu")
            self.btn_device_calibration.setEnabled(True)
            expected = addon.get("expected_display_path") or f"/gpu_addons/{addon.get('id', '<id>')}/Lib/site-packages/onnxruntime/"
            expected = expected + self._gpu_models_download_hint(gpu_models)
            self._calibration_info(
                "Phát hiện GPU nhưng chưa có gói tối ưu GPU phù hợp.\n\n"
                + self._hardware_message(status)
                + f"\n\nHãy tải: {addon.get('zip_name') or addon.get('artifact') + '-<version>.zip'}"
                + "\nGiải nén vào thư mục gốc của ứng dụng."
                + f"\nSau khi giải nén phải có đường dẫn: {expected}"
                + "\nSau đó mở lại ứng dụng và bấm Tối ưu thiết bị.",
            )
            return

        if addon and addon.get("installed") and not status.get("provider_ready"):
            self._set_execution_provider("cpu")
            self.btn_device_calibration.setEnabled(True)
            expected = addon.get("expected_display_path") or f"/gpu_addons/{addon.get('id', '<id>')}/Lib/site-packages/onnxruntime/"
            self._calibration_warning(
                "Đã thấy gói tối ưu GPU nhưng ONNX Runtime chưa nạp được provider GPU.\n\n"
                + self._hardware_message(status)
                + f"\n\nĐường dẫn cần có trong thư mục gốc của ứng dụng: {expected}"
                + "\nHãy đóng hẳn ứng dụng, mở lại rồi bấm Tối ưu thiết bị."
                + "\nNếu vẫn lỗi, hãy xóa thư mục /gpu_addons/ rồi giải nén lại gói phù hợp vào đúng thư mục gốc của ứng dụng.",
            )
            return

        if gpu_models and not gpu_models.get("installed"):
            self._set_execution_provider("cpu")
            self.btn_device_calibration.setEnabled(True)
            self._calibration_info(
                "Phát hiện GPU và gói tối ưu GPU đã sẵn sàng, nhưng còn thiếu model GPU cho ViBERT.\n\n"
                + self._hardware_message(status)
                + self._gpu_models_download_hint(gpu_models)
                + "\nSau đó mở lại ứng dụng và bấm Tối ưu thiết bị.",
            )
            return

        if not status.get("can_optimize"):
            self._set_execution_provider("cpu")
            self.btn_device_calibration.setEnabled(True)
            self._calibration_info(
                "Không tìm thấy GPU/provider phù hợp. Cấu hình hiện tại đã tối ưu ở chế độ CPU-only.\n\n"
                + self._hardware_message(status),
            )
            return

        provider = status.get("preferred_provider", "GPU")
        reply = self._calibration_question(
            "Phát hiện GPU có thể tối ưu xử lý.\n\n"
            + self._hardware_message(status)
            + f"\nProvider đề xuất: {provider}\n\n"
            "Chạy tối ưu bằng file mẫu 10 phút? Quá trình này có thể mất vài phút.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.btn_device_calibration.setEnabled(True)
            self.label_device_accel.setText("CPU-only")
            return
        self.start_device_calibration_run()

    def start_device_calibration_run(self):
        self.btn_device_calibration.setEnabled(False)
        self.label_device_accel.setText("Tối ưu 0%")
        self._device_calibration_thread = DeviceCalibrationThread(
            "run",
            model_name=self.combo_model.currentData(),
            speaker_model=self.combo_speaker_model.currentData(),
            cpu_threads=self.slider_threads.value(),
            parent=self,
        )
        self._device_calibration_thread.progress_updated.connect(self._on_device_calibration_progress)
        self._device_calibration_thread.finished_calibration.connect(self._on_device_calibration_finished)
        self._device_calibration_thread.error_occurred.connect(self._on_device_calibration_error)
        self._device_calibration_thread.start()

    def _on_device_calibration_progress(self, message, percent):
        self.label_device_accel.setText(f"{message} ({percent}%)")

    def _format_calibration_number(self, value, suffix=""):
        if value is None:
            return "N/A"
        try:
            number = float(value)
        except Exception:
            return str(value)
        if abs(number) < 0.001 and number != 0:
            return f"{number:.2e}{suffix}"
        return f"{number:.3f}{suffix}"

    def _short_calibration_stage_label(self, item):
        key = item.get("key") or ""
        label = item.get("label") or key or "Stage"
        labels = {
            "speaker_campp_embedding": "CAM++ embedding",
            "speaker_pyannote_embedding": "Pyannote embedding",
            "dnsmos": "DNSMOS",
            "punctuation": "Punctuation",
        }
        if key in labels:
            return labels[key]
        return (
            label.replace("Speaker Diarization: ", "")
            .replace("Pyannote embedding encoder", "Pyannote embedding")
            .replace("Punctuation: ViBERT punctuation fp32", "Punctuation")
            .replace("DNSMOS quality", "DNSMOS")
        )

    def _short_calibration_reason(self, item):
        if item.get("missing"):
            return "thiếu model"
        reason = item.get("reason") or ""
        reasons = {
            "accepted": "đạt",
            "diff_exceeds_tolerance": "diff vượt ngưỡng",
            "gpu_not_faster_enough": "GPU chưa nhanh hơn 20%",
            "gpu_batch_tune_failed": "batch tune lỗi",
            "model_missing": "thiếu model",
            "provider_unavailable": "provider GPU chưa sẵn sàng",
            "gpu_provider_fell_back_to_cpu": "ORT fallback về CPU",
            "provider_runtime_unsupported": "ORT/DirectML lỗi runtime",
        }
        if reason in reasons:
            return reasons[reason]
        if item.get("error"):
            return "lỗi benchmark"
        if item.get("skipped") or item.get("speedup") is None:
            return reason or "không đo GPU"
        return reason or "GPU không đạt ngưỡng"

    def _short_calibration_error(self, item, max_len=220):
        text = item.get("error") or item.get("error_detail") or ""
        if not text:
            retries = item.get("provider_retries") or []
            if retries:
                text = retries[-1].get("error") or ""
        if not text:
            return ""
        text = " ".join(str(text).split())
        replacements = {
            "requested DmlExecutionProvider but ORT created CPUExecutionProvider": (
                "ORT fallback: requested DmlExecutionProvider, actual CPUExecutionProvider"
            ),
            "requested CUDAExecutionProvider but ORT created CPUExecutionProvider": (
                "ORT fallback: requested CUDAExecutionProvider, actual CPUExecutionProvider"
            ),
            "requested OpenVINOExecutionProvider but ORT created CPUExecutionProvider": (
                "ORT fallback: requested OpenVINOExecutionProvider, actual CPUExecutionProvider"
            ),
        }
        for needle, replacement in replacements.items():
            if needle in text:
                text = replacement if text == needle else text.replace(needle, replacement)
                break
        if len(text) > max_len:
            return text[:max_len].rstrip() + "..."
        return text

    def _format_calibration_cpu_line(self, label, item, speedup_text=None):
        parts = [self._short_calibration_reason(item)]
        error = self._short_calibration_error(item)
        if error:
            parts.append(f"lỗi: {error}")
        text = "; ".join(part for part in parts if part)
        if speedup_text:
            return f"- {label}: {speedup_text}, {text}"
        return f"- {label}: {text}"

    def _stage_is_active_for_current_profile(self, item, stage_profile):
        pipeline_key = item.get("pipeline_key") or item.get("key") or ""
        key = item.get("key") or ""
        if key == "speaker_campp_embedding":
            return stage_profile.get("diarization") == stage_profile.get("diarization_campp") == "auto"
        if key == "speaker_pyannote_embedding":
            return stage_profile.get("diarization") == stage_profile.get("diarization_pyannote") == "auto"
        return stage_profile.get(pipeline_key) == "auto"

    def _inactive_stage_note(self, item):
        key = item.get("key") or ""
        if key == "speaker_campp_embedding":
            return "khi chọn CAM++"
        if key == "speaker_pyannote_embedding":
            return "khi chọn Pyannote"
        return "khi bật stage này"

    def _format_stage_calibration_lines(self, comparison, stage_profile=None):
        lines = []
        gpu_lines = []
        inactive_gpu_lines = []
        cpu_lines = []
        stage_profile = stage_profile or {}
        details = comparison.get("stage_details") or []
        for item in details:
            label = self._short_calibration_stage_label(item)
            speedup = self._format_calibration_number(item.get("speedup"), "x")
            sample_items = item.get("sample_items")
            sample_total = item.get("sample_items_total")
            sample_text = f", mẫu {sample_items}/{sample_total}" if sample_items and sample_total else ""

            if item.get("missing") or item.get("error") or item.get("skipped") or item.get("speedup") is None:
                cpu_lines.append(self._format_calibration_cpu_line(label, item))
                continue

            batch = item.get("batch")
            batch_text = f", batch {batch}" if batch else ""
            provider = (item.get("actual_provider") or "").replace("ExecutionProvider", "")
            provider_text = f", {provider}" if provider else ""
            if item.get("selected_provider") == "auto":
                line = f"- {label}: {speedup}{batch_text}{provider_text}{sample_text}"
                if self._stage_is_active_for_current_profile(item, stage_profile):
                    gpu_lines.append(line)
                else:
                    inactive_gpu_lines.append(f"{line} ({self._inactive_stage_note(item)})")
            else:
                cpu_lines.append(self._format_calibration_cpu_line(label, item, speedup))

        lines.append("GPU dùng với cấu hình hiện tại:")
        lines.extend(gpu_lines or ["- Không có stage nào đạt ngưỡng"])
        if inactive_gpu_lines:
            lines.append("")
            lines.append("GPU khả dụng khi đổi cấu hình:")
            lines.extend(inactive_gpu_lines)
        lines.append("")
        lines.append("CPU giữ:")
        lines.extend(cpu_lines or ["- Không có stage đo nào bị giữ CPU"])

        if any(item.get("error") or item.get("error_detail") for item in details):
            lines.append("")
            lines.append("Chi tiết lỗi đầy đủ: temp/device_calibration_last.json")

        advice = comparison.get("gpu_advice")
        if advice:
            lines.append("")
            lines.append("Gợi ý: " + str(advice))

        fixed = comparison.get("fixed_cpu_stages") or []
        if fixed:
            fixed_labels = []
            fixed_map = {
                "ASR encoder/decoder/joiner": "ASR",
                "Audio decode / resample": "decode/resample",
                "Silero VAD": "VAD",
                "Speaker segmentation / VBx / clustering": "speaker postprocess",
            }
            for item in fixed:
                label = item.get("label") or ""
                fixed_labels.append(fixed_map.get(label, label or "stage CPU"))
            lines.append("")
            lines.append("Luôn CPU theo PWA: " + ", ".join(fixed_labels) + ".")
        return "\n".join(lines)

    def _on_device_calibration_finished(self, report):
        selected = report.get("selected_execution_provider", "cpu")
        stage_profile = report.get("stage_execution_providers") or {}
        self._set_execution_provider(selected, stage_profile)
        self.btn_device_calibration.setEnabled(True)

        if report.get("status") == "no_gpu":
            self._calibration_info(
                "Không tìm thấy GPU/provider phù hợp. Đã giữ CPU-only.\n\n"
                + self._hardware_message(report.get("detect") or {}),
            )
            return

        comparison = report.get("comparison") or {}
        provider_text = "GPU theo từng stage" if selected == "auto" else "CPU-only"
        accepted = comparison.get("accepted_stage_count", 0)
        measured = comparison.get("measured_stage_count", 0)
        active_gpu = sum(
            1
            for item in comparison.get("stage_details") or []
            if item.get("selected_provider") == "auto"
            and self._stage_is_active_for_current_profile(item, stage_profile)
        )
        if selected != "auto" and active_gpu == 0 and accepted > 0:
            provider_text = "CPU-only hiện tại; GPU khả dụng khi đổi cấu hình"
        self.label_device_accel.setText(provider_text)
        stage_lines = self._format_stage_calibration_lines(comparison, stage_profile)
        speedup_min = float(comparison.get("speedup_min") or 1.20)
        if selected == "auto" and active_gpu > 0:
            saved_text = "Đã lưu cấu hình. File chạy sau calibration sẽ dùng ngay cấu hình này."
        elif accepted > 0:
            saved_text = (
                "Đã lưu kết quả tối ưu. Cấu hình hiện tại vẫn chạy CPU; "
                "GPU sẽ dùng khi đổi sang stage/model đạt benchmark."
            )
        else:
            saved_text = "Đã lưu cấu hình CPU-only cho máy này."
        self._calibration_info(
            f"Tối ưu hoàn tất. Kết luận: {provider_text}\n"
            f"GPU active hiện tại: {active_gpu} stage. Đạt benchmark: {accepted}/{measured} stage.\n"
            f"{saved_text}\n\n"
            f"Ngưỡng: inference GPU >= {speedup_min:.2f}x và diff đạt.\n"
            "Số bên dưới là tốc độ inference stage, không phải thời gian xử lý cả file.\n\n"
            + stage_lines,
        )

    def _on_device_calibration_error(self, message):
        self.btn_device_calibration.setEnabled(True)
        self.label_device_accel.setText("CPU-only")
        self._calibration_warning(f"Tối ưu thiết bị thất bại:\n{message}")

    def _on_save_ram_changed(self, state):
        """Cảnh báo khi tắt tiết kiệm RAM trên máy ≤ 8GB."""
        if state == 0:  # Unchecked
            import psutil
            total_gb = psutil.virtual_memory().total / 1024 / 1024 / 1024
            if total_gb <= 8:
                reply = QMessageBox.warning(
                    self, "Cảnh báo RAM",
                    f"Ê bạn chắc chứ? Máy tính bạn có vẻ yếu !?\n\n"
                    f"Máy bạn chỉ có {total_gb:.0f} GB RAM.\n"
                    f"Tắt tiết kiệm RAM có thể khiến ứng dụng chậm do tràn bộ nhớ.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.No:
                    self.check_save_ram.blockSignals(True)
                    self.check_save_ram.setChecked(True)
                    self.check_save_ram.blockSignals(False)

    def start_transcription(self):
        if not self.selected_file:
            return
        
        # Xóa dữ liệu tên Người nói cũ khi xử lý ASR mới (có thể sinh ra speaker ID khác)
        self.speaker_name_mapping = {}
        self.speaker_colors = {}
        self.block_speaker_names = {}
        self.custom_speaker_names = set()

        # Reset saved flag for new transcription
        self.json_saved = False
        self._clear_speaker_edit_history()

        # Kiểm tra xem file có JSON tồn tại trên đĩa không
        json_path = os.path.splitext(self.selected_file)[0] + '.asr.json'
        has_json_file = os.path.exists(json_path)
        
        # Nếu file có JSON, hỏi user muốn làm gì
        self._pending_json_segments = None  # Reset
        if has_json_file:
            msg_box = QMessageBox(self.window())
            msg_box.setWindowTitle("Xử lý lại")
            msg_box.setText("File này đã có dữ liệu ASR.\n\nBạn muốn xử lý như thế nào?")
            
            btn_full = msg_box.addButton("Làm lại từ đầu", QMessageBox.ButtonRole.DestructiveRole)
            btn_text_only = msg_box.addButton("ASR lại text\n(giữ phân tách Người nói)", QMessageBox.ButtonRole.AcceptRole)
            btn_cancel = msg_box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
            
            msg_box.setDefaultButton(btn_cancel)
            msg_box.exec()
            
            clicked_btn = msg_box.clickedButton()
            
            if clicked_btn == btn_cancel:
                return
            elif clicked_btn == btn_text_only:
                # Load JSON từ đĩa để lấy segments cũ
                if self._load_asr_json(json_path):
                    self._pending_json_segments = [seg.copy() for seg in self.segments]
                    self._pending_text_only_mode = True
                else:
                    # Nếu load lỗi, xử lý lại từ đầu
                    self._pending_text_only_mode = False
            else:
                # Làm lại từ đầu - xóa dữ liệu cũ
                self._pending_text_only_mode = False

        model_path = self.default_model_path
        if getattr(sys, 'frozen', False):
            application_path = os.path.dirname(sys.executable)
        else:
            application_path = os.path.dirname(os.path.abspath(__file__))

        model_folder_name = self.combo_model.currentData()

        # ROVER mode: dùng thư mục models làm base, pipeline sẽ tự load 2 model
        from core.asr_engine import ROVER_MODEL_ID, ROVER_MODEL_IDS
        is_rover = (model_folder_name == ROVER_MODEL_ID)

        # Eliana: engine riêng (core/eliana_engine.py), luồng chuẩn của model
        is_eliana = str(model_folder_name).lower().startswith("eliana-asr")

        if is_rover:
            models_dir = os.path.join(application_path, "models")
            # Kiểm tra cả 2 model tồn tại
            for mid in ROVER_MODEL_IDS:
                p = os.path.join(models_dir, mid)
                if not os.path.isdir(p):
                    show_missing_model_dialog(self, mid, p)
                    return
            model_path = models_dir  # Pipeline sẽ dùng thư mục này để tìm cả 2 model
        else:
            model_path = os.path.join(application_path, "models", model_folder_name)
            if not os.path.exists(model_path):
                show_missing_model_dialog(self, model_folder_name, model_path)
                return

        self.toggle_inputs(False)
        self.text_output.clear()
        self.progress_bar.setValue(0)
        self.player_container.setVisible(False)
        
        self.current_progress_text = "Đang khởi tạo..."
        self.start_spinner()

        self.btn_process.setEnabled(False)
        self.btn_save_json.setEnabled(False)
        self.btn_copy_text.setEnabled(False)
        self.drop_label.setEnabled(False)
        self.config_content.setEnabled(False)
        self.segments = []
        self.paragraphs = []
        self.search_matches = []
        self.current_highlight_index = -1
        self.current_highlight_partner_index = -1
        self.loaded_from_json = False
        self.text_output.clear()
        
        # Dùng get_config() để tránh duplicate logic và dễ bị desync
        config = self.get_config()
        config["rover_mode"] = is_rover
        config["asr_engine"] = "eliana" if is_eliana else ""

        # Override/thêm các field cần thiết
        config["diarization_threshold"] = self.slider_diarization_threshold.value() / 100.0  # 2 decimal places
        
        # num_speakers cần xử lý riêng vì là text "tự động" hoặc số
        num_speakers_text = self.spin_num_speakers.currentText()
        if "tự động" in num_speakers_text:
            config["num_speakers"] = -1
        else:
            try:
                config["num_speakers"] = int(num_speakers_text)
            except:
                config["num_speakers"] = -1
        
        # Nếu đang ở mode text-only (ASR lại text giữ nguyên speaker), 
        # tắt speaker diarization và lưu segments cũ để map lại
        if getattr(self, '_pending_text_only_mode', False) and self._pending_json_segments:
            config["speaker_diarization"] = False
            config["_text_only_mode"] = True
            config["_original_segments"] = self._pending_json_segments
        else:
            config["_text_only_mode"] = False
        
        # Lưu lại để _start_pipeline_with_audio dùng
        self._pending_model_path = model_path
        self._pending_config = config

        import time as _time
        self._convert_start_time = _time.time()

        # Kiểm tra: đã có WAV 16kHz trong cache chưa?
        if self.selected_file in self._playback_cache:
            cached_wav = self._playback_cache[self.selected_file]
            if os.path.exists(cached_wav):
                print(f"[Process] Using cached WAV 16kHz: {cached_wav}")
                self._start_pipeline_with_audio(cached_wav)
                return

        # Chưa có cache — cần convert?
        file_ext = os.path.splitext(self.selected_file)[1].lower()
        needs_convert = True
        if file_ext in ('.wav', '.flac'):
            try:
                import soundfile as sf
                info = sf.info(self.selected_file)
                if info.samplerate == 16000 and info.channels == 1:
                    needs_convert = False  # WAV 16kHz mono → dùng trực tiếp
            except Exception:
                pass

        if not needs_convert:
            print(f"[Process] WAV 16kHz mono, no conversion needed")
            self._start_pipeline_with_audio(self.selected_file)
            return

        # Nếu background convert đang chạy (từ set_file khi có JSON) → chờ nó xong
        if hasattr(self, '_bg_audio_thread') and self._bg_audio_thread is not None and self._bg_audio_thread.isRunning():
            print(f"[Process] Waiting for background audio conversion...")
            self.current_progress_text = "Đang chuyển đổi audio (ffmpeg soxr)..."
            # Disconnect tất cả slot cũ (tránh double-fire với _on_audio_converted từ set_file)
            try:
                self._bg_audio_thread.finished_converting.disconnect()
            except TypeError:
                pass
            self._bg_audio_thread.finished_converting.connect(self._on_convert_then_start)
            return

        # Cần convert mới — spawn thread, chờ xong rồi start pipeline
        print(f"[Process] Converting audio to WAV 16kHz mono (ffmpeg soxr)...")
        self.current_progress_text = "Đang chuyển đổi audio (ffmpeg soxr)..."
        self._bg_audio_thread = BackgroundAudioConvertThread(self.selected_file)
        self._bg_audio_thread.finished_converting.connect(self._on_convert_then_start)
        self._bg_audio_thread.start()

    def _on_convert_then_start(self, converted_path):
        """Callback khi convert xong → cache + start pipeline."""
        if converted_path != self.selected_file:
            self._playback_cache[self.selected_file] = converted_path
            print(f"[Process] Audio converted: {converted_path}")
        self._start_pipeline_with_audio(converted_path)

    def _start_pipeline_with_audio(self, audio_file_path):
        """Start transcription pipeline với file audio đã chuẩn bị."""
        import time as _time
        model_path = self._pending_model_path
        config = self._pending_config

        # Tính thời gian convert, truyền vào config để pipeline cộng vào upload_convert
        convert_elapsed = _time.time() - getattr(self, '_convert_start_time', _time.time())
        config["_pre_convert_time"] = convert_elapsed

        self.transcriber = TranscriberThread(audio_file_path, model_path, config)
        self.transcriber.progress.connect(self.update_progress)
        self.transcriber.finished.connect(self.on_finished)
        self.transcriber.error.connect(self.on_error)
        self.transcriber.start()

    def update_spinner(self):
        self.spinner_idx = (self.spinner_idx + 1) % len(self.spinner_chars)
        spinner = self.spinner_chars[self.spinner_idx]
        self.progress_bar.setFormat(f"{spinner} {self.current_progress_text}")

    def start_spinner(self):
        self.spinner_idx = 0
        if not self.spinner_timer.isActive():
            self.spinner_timer.start(80)

    def stop_spinner(self):
        if self.spinner_timer.isActive():
            self.spinner_timer.stop()

    def update_progress(self, msg):
        self.start_spinner()
        
        if msg.startswith("PHASE:"):
            try:
                parts = msg.split("|", 2)
                if len(parts) >= 3:
                    phase_name = parts[0].replace("PHASE:", "")
                    display_text = parts[1]
                    percentage = int(parts[2])
                    self.progress_bar.setValue(percentage)
                    # Thêm cảnh báo cho phase Diarization
                    if phase_name == "Diarization":
                        self.current_progress_text = f"{display_text} ({percentage}%) - chạy lâu, có thể đứng giao diện một chút, vui lòng chờ"
                    else:
                        self.current_progress_text = f"{display_text} ({percentage}%)"
            except:
                pass
        elif msg.startswith("Progress:"):
            try:
                match = re.search(r'Progress:\s*(\d+)%', msg)
                if match:
                    val = int(match.group(1))
                    self.progress_bar.setValue(val)
                    self.current_progress_text = f"Đang xử lý... ({val}%)"
            except:
                pass
        else:
            self.current_progress_text = f"{msg} 0%"

    def _map_speakers_to_new_segments(self, new_segments, original_segments):
        """Map speaker từ segments cũ sang segments mới dựa trên thớigian"""
        if not original_segments or not new_segments:
            return new_segments
        
        # Tạo danh sách các speaker blocks từ segments cũ
        speaker_blocks = []
        current_speaker = None
        block_start = 0
        block_end = 0
        
        for seg in original_segments:
            speaker = seg.get('speaker', '')
            speaker_id = seg.get('speaker_id', 0)
            seg_start = seg.get('start', seg.get('start_time', 0))
            seg_end = seg.get('end', seg_start + 1.0)
            
            if speaker != current_speaker:
                if current_speaker is not None:
                    speaker_blocks.append({
                        'speaker': current_speaker,
                        'speaker_id': speaker_blocks[-1]['speaker_id'] if speaker_blocks else speaker_id,
                        'start': block_start,
                        'end': block_end
                    })
                block_start = seg_start
                current_speaker = speaker
            block_end = seg_end
        
        # Thêm block cuối
        if current_speaker is not None and original_segments:
            last_seg = original_segments[-1]
            speaker_blocks.append({
                'speaker': current_speaker,
                'speaker_id': last_seg.get('speaker_id', 0),
                'start': block_start,
                'end': block_end
            })
        
        # Map speaker cho segments mới dựa trên thớigian overlap
        for new_seg in new_segments:
            seg_start = new_seg.get('start', 0)
            seg_end = new_seg.get('end', seg_start + 1.0)
            seg_mid = (seg_start + seg_end) / 2  # Dùng midpoint để xác định speaker
            
            # Tìm speaker block chứa midpoint của segment
            best_speaker = speaker_blocks[0]['speaker'] if speaker_blocks else 'Người nói 1'
            best_speaker_id = speaker_blocks[0]['speaker_id'] if speaker_blocks else 0
            
            for block in speaker_blocks:
                if block['start'] <= seg_mid <= block['end']:
                    best_speaker = block['speaker']
                    best_speaker_id = block['speaker_id']
                    break
            
            new_seg['speaker'] = best_speaker
            new_seg['speaker_id'] = best_speaker_id
        
        return new_segments
    
    def _merge_overlap_segments(self):
        """Merge overlap_segments vào self.segments tại đúng timestamp.

        Mỗi overlap entry (2 người nói cùng thời điểm) được insert vào timeline
        sorted by start. Mỗi segment được đánh dấu `overlap=True`.

        Render logic hiện tại sẽ hiển thị như segment bình thường, nhưng với
        flag `overlap` để UI có thể styling khác (prefix/icon).
        """
        if not getattr(self, 'overlap_segments', None):
            return
        # Convert overlap entries sang format segment chuẩn
        for ov in self.overlap_segments:
            seg = {
                'text': ov.get('text', ''),
                'start': float(ov.get('start', 0)),
                'start_time': float(ov.get('start', 0)),
                'end': float(ov.get('end', 0)),
                'speaker': ov.get('speaker', f"Người nói {ov.get('speaker_id', 0) + 1}"),
                'speaker_id': ov.get('speaker_id', 0),
                'overlap': True,
                'raw_words': ov.get('raw_words', []),
                'partials': [{'text': ov.get('text', ''), 'timestamp': float(ov.get('end', 0))}],
            }
            self.segments.append(seg)
        # Re-sort theo start
        self.segments.sort(key=lambda s: s.get('start', s.get('start_time', 0)))

    def on_finished(self, text, result_data):
        try:
            self.segments = result_data.get("segments", [])
            # Sort segments theo thớigian để đảm bảo index khớp với thứ tự hiển thị
            self.segments.sort(key=lambda x: x.get('start', 0))
            self.paragraphs = result_data.get("paragraphs", [])
            self.has_speaker_diarization = result_data.get("has_speaker_diarization", False)
            self.speaker_segments_raw = result_data.get("speaker_segments_raw", [])
            # Overlap segments (parallel entries cho vùng overlap) — additive field
            self.overlap_segments = result_data.get("overlap_segments", []) or []
            # Merge overlap segments vào timeline chính với flag overlap=True
            # để UI có thể render + highlight cùng lúc với non-overlap segments.
            self._merge_overlap_segments()
            # Hồ sơ giọng nói — tên tự nhận diện + cache mẫu cho click-to-save.
            # setdefault: KHÔNG ghi đè tên người dùng đã sửa thủ công.
            spd = result_data.get("speaker_profile") or {}
            self._spk_sample_cache = spd.get("samples") or {}
            self.speaker_matches = spd.get("matches") or {}
            self.speaker_profile_recording_id = spd.get("recording_id")
            for _sid, _nm in (spd.get("names") or {}).items():
                self.speaker_name_mapping.setdefault(_sid, _nm)
            for _sid, _cl in (spd.get("colors") or {}).items():
                self.speaker_colors.setdefault(_sid, _cl)
            timing = result_data.get("timing", {})
            
            # Nếu đang ở mode text-only, map speaker từ segments cũ sang mới
            if getattr(self, '_pending_text_only_mode', False) and self._pending_json_segments:
                print(f"[Text-Only Mode] Mapping speakers from {len(self._pending_json_segments)} old segments to {len(self.segments)} new segments")
                self.segments = self._map_speakers_to_new_segments(self.segments, self._pending_json_segments)
                self.has_speaker_diarization = True
                # Tạo speaker_segments_raw từ segments đã map
                unique_speakers = {}
                for seg in self.segments:
                    speaker_id = seg.get('speaker_id', 0)
                    speaker_name = seg.get('speaker', f'Người nói {speaker_id + 1}')
                    if speaker_id not in unique_speakers:
                        unique_speakers[speaker_id] = {
                            'speaker': speaker_name,
                            'speaker_id': speaker_id,
                            'start': seg.get('start', 0),
                            'end': seg.get('end', 0)
                        }
                    else:
                        unique_speakers[speaker_id]['end'] = seg.get('end', unique_speakers[speaker_id]['end'])
                self.speaker_segments_raw = list(unique_speakers.values())
                print(f"[Text-Only Mode] Mapped {len(unique_speakers)} unique speakers")
            
            # Cleanup
            self._pending_text_only_mode = False
            self._pending_json_segments = None
            self._clear_speaker_edit_history()
            
            # Tạo partials cho mỗi segment (nếu chưa có)
            for seg in self.segments:
                if 'partials' not in seg or not seg['partials']:
                    seg_start = seg.get('start', 0)
                    seg_end = seg.get('end', seg_start + 1.0)
                    seg['partials'] = [{
                        'text': seg.get('text', ''),
                        'timestamp': seg_end
                    }]
                # Đảm bảo có start_time (dùng cho logic highlight)
                if 'start_time' not in seg:
                    seg['start_time'] = seg.get('start', 0)
                # Đảm bảo speaker_id là int (diarization trả về int)
                if 'speaker_id' in seg:
                    try:
                        seg['speaker_id'] = int(seg['speaker_id'])
                    except (ValueError, TypeError):
                        pass  # giữ nguyên nếu không convert được
            
            self._last_rendered_highlight = -1
            self.render_text_content(immediate=True)
            
            if self.has_speaker_diarization and self.speaker_segments_raw:
                self.display_raw_speaker_segments(self.speaker_segments_raw, self.segments)
            else:
                self.text_speaker_raw_output.setPlainText("Chưa có dữ liệu phân tách Người nói.")
            
            total = timing.get("total", 0.0)
            
            def fmt_time(t):
                if t is None: t = 0.0
                if t < 60: return f"{t:.1f}s"
                m = int(t // 60)
                s = int(t % 60)
                return f"{m}m {s}s"
            
            upload_convert = timing.get("upload_convert", 0.0)
            transcription_detail = timing.get("transcription_detail", 0.0)
            sentence_seg = timing.get("sentence_segmentation", 0.0)
            punctuation = timing.get("punctuation", 0.0)
            alignment = timing.get("alignment", 0.0)
            diarization = timing.get("diarization", 0.0)
            
            time_str = fmt_time(total)
            
            details = f"📊 TỔNG THỜI GIAN: {time_str}\n\n📝 CHI TIẾT CÁC GIAI ĐOẠN:"
            
            if upload_convert > 0.01:
                details += f"\n  • Tải & chuẩn hóa audio: {fmt_time(upload_convert)}"
            if transcription_detail > 0.01:
                details += f"\n  • Nhận dạng giọng nói: {fmt_time(transcription_detail)}"
            if sentence_seg > 0.01:
                details += f"\n  • Phân tách câu: {fmt_time(sentence_seg)}"
            if punctuation > 0.01:
                details += f"\n  • Thêm dấu câu: {fmt_time(punctuation)}"
            if alignment > 0.01:
                details += f"\n  • Căn chỉnh thời gian: {fmt_time(alignment)}"
            if diarization > 0.01 and self.check_speaker_diarization.isChecked():
                details += f"\n  • Phân đoạn Người nói: {fmt_time(diarization)}"
            
            # Lưu details + timing để dùng khi DNSMOS xong
            self._finish_details = details
            self._finish_time_str = time_str

            # ASR confidence (tính ngay từ data có sẵn, không I/O)
            self._finish_asr_conf = ""
            try:
                all_probs = []
                for seg in self.segments:
                    for w in seg.get("raw_words", []):
                        p = w.get("prob")
                        if p and 0 < p <= 1:
                            all_probs.append(p)
                if all_probs:
                    avg_conf = sum(all_probs) / len(all_probs)
                    c_icon = "🟢" if avg_conf >= 0.80 else ("🟡" if avg_conf >= 0.65 else "🔴")
                    self._finish_asr_conf = f"\n  {c_icon} Độ tự tin ASR: {avg_conf:.0%}"
            except Exception:
                pass

            if self.selected_file and os.path.exists(self.selected_file):
                # Dùng WAV 16kHz cache (đã convert trước pipeline) thay vì _get_playback_path (pydub)
                if self.selected_file in self._playback_cache:
                    playback_path = self._playback_cache[self.selected_file]
                else:
                    playback_path = self.selected_file  # WAV gốc đã 16kHz mono
                url = QUrl.fromLocalFile(os.path.abspath(playback_path))
                self.player.setSource(url)
                self.player_container.setVisible(True)
                self.btn_play.setEnabled(True)

            self.toggle_inputs(True)
            self.btn_save_json.setEnabled(True)
            self.btn_copy_text.setEnabled(True)

            if self.segments and self.selected_file:
                self.btn_rerun_diarization.setEnabled(True)

            # Dùng DNSMOS đã tính sẵn trong pipeline (quality_info)
            pipeline_dnsmos = result_data.get("quality_info")
            self._show_finish_with_dnsmos(pipeline_dnsmos)
        except Exception as e:
            import traceback
            QMessageBox.critical(self.window(), "Lỗi hiển thị", f"Lỗi UI: {e}")

    def _show_finish_with_dnsmos(self, pipeline_dnsmos):
        """Dùng DNSMOS đã tính sẵn từ pipeline → hiện message box ngay."""
        dnsmos_str = ""
        if pipeline_dnsmos:
            sig = pipeline_dnsmos.get('dnsmos_sig', 0)
            bak = pipeline_dnsmos.get('dnsmos_bak', 0)
            ovrl = pipeline_dnsmos.get('dnsmos_ovrl', 0)
            if ovrl > 0:
                q_icon = "🟢" if ovrl >= 3.5 else ("🟡" if ovrl >= 2.5 else "🔴")
                dnsmos_str = f"\n  {q_icon} Giọng nói: {sig:.2f}/5 | Nền: {bak:.2f}/5"

        self._show_finish_dialog(dnsmos_str)

    def _show_finish_dialog(self, dnsmos_str):
        """Hiện message box kết quả cuối cùng."""
        # Stop spinner + set progress bar hoàn tất
        self.stop_spinner()
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"✓ Hoàn tất ({self._finish_time_str})")

        quality_str = ""
        if dnsmos_str or self._finish_asr_conf:
            quality_str = "\n\n🎙️ CHẤT LƯỢNG:" + dnsmos_str + self._finish_asr_conf

        p_win = None if self.window().isMinimized() or self.window().isHidden() else self.window()
        QMessageBox.information(p_win, "Thành công",
            f"Đã chuyển đổi xong!\n\n{self._finish_details}{quality_str}\n\n"
            f"Bạn có thể nghe lại và bấm vào câu để tua.")

    def save_asr_json(self):
        """Lưu kết quả ASR hiện tại vào file JSON"""
        if not self.selected_file:
            QMessageBox.warning(self.window(), "Lỗi", "Chưa chọn file âm thanh!")
            return
        if not self.segments:
            QMessageBox.warning(self.window(), "Lỗi", "Chưa có dữ liệu để lưu!")
            return
        
        json_path = os.path.splitext(self.selected_file)[0] + '.asr.json'
        
        # Hỏi overwrite nếu file đã tồn tại
        if os.path.exists(json_path):
            reply = QMessageBox.question(self.window(), "Ghi đè",
                f"File JSON đã tồn tại:\n{os.path.basename(json_path)}\n\nBạn muốn ghi đè?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )
            if reply == QMessageBox.StandardButton.No:
                return
        
        try:
            model_name = self.combo_model.currentData() if hasattr(self, 'combo_model') else 'unknown'
            duration_sec = self.player_duration / 1000.0 if self.player_duration > 0 else 0

            json_data = serialize_segments(
                self.segments,
                speaker_name_mapping=self.speaker_name_mapping,
                speaker_colors=self.speaker_colors,
                model_name=model_name,
                model_type='file',
                duration_sec=duration_sec,
                overlap_segments=getattr(self, 'overlap_segments', None),
            )

            # Lưu nội dung tab Người nói vào JSON
            speaker_tab_text = self.text_speaker_raw_output.toPlainText()
            if speaker_tab_text and speaker_tab_text != "Không có dữ liệu phân tách Người nói.":
                json_data['speaker_diarization_text'] = speaker_tab_text
            json_data['transcript_text'] = self._format_current_text_with_speakers()

            _save_asr_json_file(json_path, json_data)
            
            # Mark as saved
            self.json_saved = True
            
            QMessageBox.information(self.window(), "Thành công", 
                f"Đã lưu kết quả ASR!\n\n📄 {os.path.basename(json_path)}")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self.window(), "Lỗi", f"Không thể lưu JSON:\n{str(e)}")
    
    def _format_current_text_with_speakers(self):
        paragraphs = []
        current_speaker = None
        current_texts = []

        def _flush_paragraph():
            if not current_texts:
                return
            if current_speaker:
                paragraphs.append(f"{current_speaker}:\n{' '.join(current_texts)}")
            else:
                paragraphs.append(' '.join(current_texts))

        for seg in self.segments:
            text = seg.get('text', '').strip()
            if not text:
                continue

            speaker = seg.get('speaker', '')
            speaker_id = seg.get('speaker_id', 0)
            display_name = self.speaker_name_mapping.get(str(speaker_id), speaker) or ''

            if display_name != current_speaker:
                _flush_paragraph()
                current_speaker = display_name
                current_texts = [text]
            else:
                current_texts.append(text)

        _flush_paragraph()
        return '\n'.join(paragraphs)

    def copy_text_to_clipboard(self):
        """Sao chép toàn bộ nội dung văn bản vào clipboard"""
        if not self.segments:
            QMessageBox.warning(self.window(), "Lỗi", "Chưa có dữ liệu để sao chép!")
            return
        
        try:
            from PyQt6.QtWidgets import QApplication
            
            # Tạo text từ segments - giống format hiển thị trên view
            paragraphs = []
            current_speaker = None  # None = chưa init; '' = không có speaker; tên = có speaker
            current_texts = []

            def _flush_paragraph():
                if not current_texts:
                    return
                if current_speaker:
                    paragraphs.append(f"{current_speaker}:\n{' '.join(current_texts)}")
                else:
                    paragraphs.append(' '.join(current_texts))

            for seg in self.segments:
                speaker = seg.get('speaker', '')
                text = seg.get('text', '').strip()

                if not text:
                    continue

                # Kiểm tra speaker name mapping
                speaker_id = seg.get('speaker_id', 0)
                sid_str = str(speaker_id)
                if sid_str in self.speaker_name_mapping:
                    display_name = self.speaker_name_mapping[sid_str]
                else:
                    display_name = speaker
                display_name = display_name or ''

                # Đổi speaker (kể cả khi từ có sang không có hoặc ngược lại) → flush paragraph cũ
                if display_name != current_speaker:
                    _flush_paragraph()
                    current_speaker = display_name
                    current_texts = [text]
                else:
                    current_texts.append(text)

            _flush_paragraph()

            full_text = self._format_current_text_with_speakers()
            
            # Copy vào clipboard
            clipboard = QApplication.clipboard()
            clipboard.setText(full_text)
            
            # Hiển thị thông báo
            QMessageBox.information(self.window(), "Thành công", 
                f"Đã sao chép {len(full_text)} ký tự vào clipboard!")
            
        except Exception as e:
            QMessageBox.critical(self.window(), "Lỗi", f"Không thể sao chép:\n{str(e)}")
    
    def _load_asr_json(self, json_path):
        """Load dữ liệu ASR từ file JSON"""
        try:
            data = load_asr_json(json_path)
            segments, speaker_mapping, speaker_colors, has_speakers = deserialize_segments(data)

            self.segments = segments
            self.overlap_segments = deserialize_overlap_segments(data)
            self._merge_overlap_segments()
            self.speaker_name_mapping = speaker_mapping
            self.speaker_colors = speaker_colors
            self.has_speaker_diarization = has_speakers
            self.current_highlight_index = -1
            self.current_highlight_partner_index = -1
            self._last_rendered_highlight = -1

            # Hiển thị tab Người nói từ JSON
            spk_text = data.get('speaker_diarization_text', '')
            if spk_text:
                self.text_speaker_raw_output.setPlainText(spk_text)

            # Render
            self.render_text_content(immediate=True)

            # Mark as saved since data was loaded from existing JSON file
            self.json_saved = True
            self._clear_speaker_edit_history()

            # File mở lại không có cache mẫu trong RAM → trích nền khi audio sẵn sàng
            self.speaker_profile_recording_id = None
            self._maybe_prepare_profile_samples()

            print(f"[_load_asr_json] Loaded {len(self.segments)} segments from {json_path}")
            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[_load_asr_json] Error: {e}")
            return False

    def perform_search(self, query):
        if not self.segments:
            return
        
        if not query or not query.strip():
            self.clear_search()
            return
            
        self.last_query = query
        self.search_matches = []
        self.current_search_index = -1
        
        query_norm = normalize_vietnamese(query)
        query_lower = query.lower()
        
        # Build concatenated text with segment boundaries mapping
        # This allows searching across segment boundaries
        concatenated_parts = []
        seg_boundaries = []  # List of (global_start, global_end, seg_idx, seg_start_pos)
        global_pos = 0
        
        for i, seg in enumerate(self.segments):
            text = seg.get('text', '')
            if not text:
                continue
            
            seg_start_global = global_pos
            seg_end_global = global_pos + len(text)
            
            concatenated_parts.append(text)
            seg_boundaries.append({
                'global_start': seg_start_global,
                'global_end': seg_end_global,
                'seg_idx': i,
                'text': text,
                'text_lower': text.lower(),
                'text_norm': normalize_vietnamese(text)
            })
            
            global_pos = seg_end_global + 1  # +1 for space separator between segments
            concatenated_parts.append(' ')  # Add space separator
        
        concatenated_text = ''.join(concatenated_parts)
        concatenated_lower = concatenated_text.lower()
        concatenated_norm = normalize_vietnamese(concatenated_text)
        
        # Helper function to map global position to segment position
        def map_global_to_seg(global_pos):
            """Map global position to (seg_idx, local_pos)"""
            for boundary in seg_boundaries:
                if boundary['global_start'] <= global_pos < boundary['global_end']:
                    return boundary['seg_idx'], global_pos - boundary['global_start']
            # Check if at boundary (last position of a segment)
            for boundary in seg_boundaries:
                if global_pos == boundary['global_end']:
                    return boundary['seg_idx'], global_pos - boundary['global_start']
            return None, None
        
        # Search in concatenated text (case-insensitive)
        start = 0
        while True:
            idx = concatenated_lower.find(query_lower, start)
            if idx == -1:
                break
            
            match_end = idx + len(query)
            
            # Find which segment(s) this match spans
            start_seg_idx, start_local = map_global_to_seg(idx)
            end_seg_idx, end_local = map_global_to_seg(match_end - 1)  # -1 because match_end is exclusive
            
            if start_seg_idx is None:
                start = idx + 1
                continue
            
            if end_seg_idx is None:
                # Match extends beyond last segment, adjust
                end_seg_idx = len(self.segments) - 1
                end_local = len(self.segments[end_seg_idx].get('text', ''))
            
            # Add match for each segment that the query spans
            if start_seg_idx == end_seg_idx:
                # Match within single segment
                seg_text = self.segments[start_seg_idx].get('text', '')
                end_pos = min(start_local + len(query), len(seg_text))
                self.search_matches.append({
                    'seg_idx': start_seg_idx,
                    'start': start_local,
                    'end': end_pos,
                    'text': seg_text[start_local:end_pos],
                    'score': 1.0
                })
            else:
                # Match spans multiple segments
                # Add match to first segment (from start to end of segment)
                seg_text_first = self.segments[start_seg_idx].get('text', '')
                first_seg_match_len = len(seg_text_first) - start_local
                self.search_matches.append({
                    'seg_idx': start_seg_idx,
                    'start': start_local,
                    'end': len(seg_text_first),
                    'text': seg_text_first[start_local:],
                    'score': 1.0,
                    'spans_to_next': True  # Mark that this match continues to next segment
                })
                
                # Add match to second segment (from start of segment)
                # Calculate how much of query goes into second segment
                query_remaining = len(query) - first_seg_match_len - 1  # -1 for space separator
                seg_text_second = self.segments[end_seg_idx].get('text', '')
                second_end = min(int(query_remaining), len(seg_text_second))
                if second_end > 0:
                    self.search_matches.append({
                        'seg_idx': end_seg_idx,
                        'start': 0,
                        'end': second_end,
                        'text': seg_text_second[:second_end],
                        'score': 1.0,
                        'continued_from_prev': True  # Mark that this is continuation
                    })
            
            start = idx + 1
        
        # Also search with normalized text (for Vietnamese accent-insensitive search)
        start = 0
        while True:
            idx = concatenated_norm.find(query_norm, start)
            if idx == -1:
                break
            
            match_end = idx + len(query_norm)
            
            start_seg_idx, start_local = map_global_to_seg(idx)
            end_seg_idx, end_local = map_global_to_seg(match_end - 1)
            
            if start_seg_idx is None:
                start = idx + 1
                continue
            
            if end_seg_idx is None:
                end_seg_idx = len(self.segments) - 1
                end_local = len(self.segments[end_seg_idx].get('text', ''))
            
            # Map normalized position to original position within the segment
            seg_text = self.segments[start_seg_idx].get('text', '')
            orig_start = self._map_norm_to_orig(seg_text, start_local)
            
            # Check for duplicate (already found by exact search)
            is_duplicate = False
            for existing in self.search_matches:
                if existing['seg_idx'] == start_seg_idx and abs(existing['start'] - orig_start) < 2:
                    is_duplicate = True
                    break
            
            if not is_duplicate and orig_start < len(seg_text):
                if start_seg_idx == end_seg_idx:
                    # Match within single segment - use original end
                    end_boundary = seg_boundaries[start_seg_idx]
                    match_len_in_seg = end_boundary['global_end'] - (end_boundary['global_start'] + start_local)
                    if match_len_in_seg > len(query_norm):
                        match_len_in_seg = len(query_norm)
                    
                    orig_end = self._map_norm_to_orig(seg_text, start_local + match_len_in_seg)
                    orig_end = min(orig_end, len(seg_text))
                    
                    self.search_matches.append({
                        'seg_idx': start_seg_idx,
                        'start': orig_start,
                        'end': orig_end,
                        'text': seg_text[orig_start:orig_end],
                        'score': 0.9
                    })
                else:
                    # Match spans multiple segments - add match to first segment
                    orig_end = len(seg_text)
                    self.search_matches.append({
                        'seg_idx': start_seg_idx,
                        'start': orig_start,
                        'end': orig_end,
                        'text': seg_text[orig_start:],
                        'score': 0.9,
                        'spans_to_next': True
                    })
                    
                    # Add match to second segment (normalized)
                    seg_text_second = self.segments[end_seg_idx].get('text', '')
                    if seg_text_second:
                        # Find the boundary for start segment
                        start_boundary = None
                        for boundary in seg_boundaries:
                            if boundary['seg_idx'] == start_seg_idx:
                                start_boundary = boundary
                                break
                        
                        # Calculate remaining length after first segment
                        if start_boundary:
                            first_seg_norm_len = start_boundary['global_end'] - (start_boundary['global_start'] + start_local)
                        else:
                            first_seg_norm_len = len(normalize_vietnamese(seg_text)) - start_local
                        remaining_norm_len = len(query_norm) - first_seg_norm_len - 1  # -1 for space
                        
                        # Map remaining length to original length in second segment
                        second_norm_text = normalize_vietnamese(seg_text_second)
                        actual_remaining = min(int(remaining_norm_len), len(second_norm_text))
                        orig_end_second = self._map_norm_to_orig(seg_text_second, actual_remaining)
                        orig_end_second = min(orig_end_second, len(seg_text_second))
                        
                        if orig_end_second > 0:
                            self.search_matches.append({
                                'seg_idx': end_seg_idx,
                                'start': 0,
                                'end': orig_end_second,
                                'text': seg_text_second[:orig_end_second],
                                'score': 0.9,
                                'continued_from_prev': True
                            })
            
            start = idx + 1
        
        self.search_matches.sort(key=lambda x: (x['seg_idx'], x['start']))
        
        count = len(self.search_matches)
        self.search_widget.label_count.setText(f"0/{count}")
        self.search_widget.set_has_results(count > 0)
        
        if count > 0:
            self.current_search_index = 0
            self.navigate_search(0)
        else:
            self.render_text_content()

    def _map_norm_to_orig(self, original, norm_idx):
        if norm_idx <= 0:
            return 0
        
        base_count = 0
        for i, c in enumerate(original):
            # Xử lý 'đ' giống như trong normalize_vietnamese
            if c.lower() == 'đ':
                base_count += 1
                if base_count > norm_idx:
                    return i
                continue
            
            decomposed = unicodedata.normalize('NFD', c)
            is_base = len(decomposed) > 0 and unicodedata.category(decomposed[0]) != 'Mn'
            if len(decomposed) == 0 or is_base:
                base_count += 1
            if base_count > norm_idx:
                return i
        
        return len(original)

    def navigate_search(self, direction):
        if not self.search_matches:
            return
            
        self.current_search_index = (self.current_search_index + direction) % len(self.search_matches)
        
        self.search_widget.label_count.setText(f"{self.current_search_index + 1}/{len(self.search_matches)}")
        
        self._last_rendered_highlight = -1
        self.render_text_content(immediate=True)
        
        match = self.search_matches[self.current_search_index]
        # Scroll sau khi render đã cập nhật HTML
        QTimer.singleShot(10, lambda: self.scroll_to_segment(match['seg_idx']))

    def clear_search(self):
        self.search_widget.input.clear()
        self.search_widget.label_count.setText("0/0")
        self.search_matches = []
        self.current_search_index = -1
        self._last_rendered_highlight = -1
        self.search_widget.set_has_results(False)
        self.render_text_content(immediate=True)

    def scroll_to_segment(self, seg_idx):
        # Scroll đến anchor seg_{seg_idx} (được thêm trong _do_render)
        self.text_output.scrollToAnchor(f"seg_{seg_idx}")
        QTimer.singleShot(50, lambda: self._ensure_segment_visible(seg_idx))

    def _ensure_segment_visible(self, seg_idx):
        if 0 <= seg_idx < len(self.segments):
            self.text_output.scrollToAnchor(f"seg_{seg_idx}")

    def render_text_content(self, immediate=False):
        if not self.segments:
            return
        
        if immediate:
            self._do_render()
        else:
            self.render_debounce_timer.stop()
            self.render_debounce_timer.start(50)

    def _apply_low_confidence_color(self, text, seg_idx, is_highlighted=False):
        """Đổi màu chữ vùng nghi ngờ ASR lỗi.

        Bình thường: low_confidence (cam kem nhạt trên nền tối / ochre đậm trên
        nền sáng — theo theme).
        Khi highlight (nền vàng): text_dark — xám #888888 cũ có contrast chỉ
        ~2.3:1 trên nền vàng #ffd700, gần như không đọc được.
        """
        if seg_idx >= len(self.segments):
            return text
        raw_words = self.segments[seg_idx].get('raw_words', [])
        if not raw_words:
            return text

        suspect_color = COLORS['text_dark'] if is_highlighted else COLORS.get('low_confidence', '#DFC8B0')

        # Tìm vị trí từ nghi ngờ
        positions = []
        seg_text_lower = text.lower()
        search_pos = 0
        for rw in raw_words:
            word = rw.get('text', '').strip()
            if not word:
                continue
            is_suspect = bool(rw.get('suspect') or rw.get('_suspect_level')
                              or rw.get('gap_after_ms') or rw.get('gap_before_ms'))
            idx = seg_text_lower.find(word.lower(), search_pos)
            if idx >= 0:
                if is_suspect:
                    positions.append((idx, idx + len(word)))
                search_pos = idx + len(word)

        if not positions:
            return text

        # Gom từ liền kề thành vùng (chỉ space giữa → gom)
        regions = []
        i = 0
        while i < len(positions):
            rs, re = positions[i]
            j = i + 1
            while j < len(positions):
                gap = text[re:positions[j][0]].strip()
                if len(gap) == 0:
                    re = positions[j][1]
                    j += 1
                else:
                    break
            regions.append((rs, re))
            i = j

        # Build HTML — chỉ đổi color, không background/border
        result = []
        last_end = 0
        for start, end in regions:
            if start > last_end:
                result.append(text[last_end:start])
            region_text = text[start:end]
            result.append(f"<span style='color:{suspect_color};'>{region_text}</span>")
            last_end = end
        if last_end < len(text):
            result.append(text[last_end:])

        return ''.join(result)

    def _render_text_with_search_highlight(self, text, anchor_id, seg_idx, chunk_start_pos=0):
        """Render text với search highlight nếu có.

        Args:
            text: Text cần render
            anchor_id: ID của anchor
            seg_idx: Index của segment
            chunk_start_pos: Vị trí bắt đầu của chunk này trong segment (để tính offset)

        Returns:
            HTML string với highlight nếu cần
        """
        # Escape HTML trước
        display_text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        is_audio_highlight = (self.current_highlight_index == anchor_id or
                              self.current_highlight_partner_index == anchor_id)

        # Kiểm tra có search matches không
        if not self.search_matches or self.current_search_index < 0:
            # Không có search → safe apply suspect color (không bị search cắt vỡ)
            display_text = self._apply_low_confidence_color(display_text, seg_idx, is_highlighted=is_audio_highlight)
            if is_audio_highlight:
                return f"<a href='s_{anchor_id}' style='color: {COLORS['text_dark']}; text-decoration: none; background-color: {COLORS['highlight']}; padding: 2px 4px; border-radius: 3px; border: 1px solid {COLORS['highlight']};'>{display_text}</a>"
            else:
                return f"<a href='s_{anchor_id}' style='color: {COLORS['text_primary']}; text-decoration: none;'>{display_text}</a>"

        # Có search matches - tìm các matches trong đoạn text này
        chunk_end_pos = chunk_start_pos + len(text)
        matches_in_chunk = []
        
        for match_idx, match in enumerate(self.search_matches):
            if match['seg_idx'] == seg_idx:
                match_start = match['start']
                match_end = match['end']
                
                # Kiểm tra match có nằm trong chunk này không
                if match_start < chunk_end_pos and match_end > chunk_start_pos:
                    # Điều chỉnh vị trí relative với chunk
                    rel_start = max(0, match_start - chunk_start_pos)
                    rel_end = min(len(text), match_end - chunk_start_pos)
                    
                    # Check if this match is the current one
                    is_current = (match_idx == self.current_search_index)
                    
                    # Also check if this match is part of a multi-segment match
                    # If this match spans to next and current points to it, next is also current
                    # If this match continues from prev and current points to prev, this is also current
                    if not is_current:
                        if match.get('continued_from_prev') and self.current_search_index >= 0:
                            # Check if the previous match is current and spans to this
                            prev_match_idx = match_idx - 1
                            if prev_match_idx == self.current_search_index:
                                prev_match = self.search_matches[prev_match_idx]
                                if prev_match.get('spans_to_next'):
                                    is_current = True
                        elif match.get('spans_to_next') and self.current_search_index >= 0:
                            # Check if the next match is current and continues from this
                            next_match_idx = match_idx + 1
                            if next_match_idx == self.current_search_index:
                                next_match = self.search_matches[next_match_idx]
                                if next_match.get('continued_from_prev'):
                                    is_current = True
                    
                    matches_in_chunk.append({
                        'start': rel_start,
                        'end': rel_end,
                        'is_current': is_current
                    })
        
        if not matches_in_chunk:
            # Không có match trong chunk này
            is_audio_highlight = (self.current_highlight_index == anchor_id or
                              self.current_highlight_partner_index == anchor_id)
            if is_audio_highlight:
                return f"<a href='s_{anchor_id}' style='color: {COLORS['text_dark']}; text-decoration: none; background-color: {COLORS['highlight']}; padding: 2px 4px; border-radius: 3px; border: 1px solid {COLORS['highlight']};'>{display_text}</a>"
            else:
                return f"<a href='s_{anchor_id}' style='color: {COLORS['text_primary']}; text-decoration: none;'>{display_text}</a>"
        
        # Có matches - cần cắt text và render từng phần
        # Sắp xếp matches theo vị trí
        matches_in_chunk.sort(key=lambda x: x['start'])
        
        # Merge các matches chồng lấp
        merged_matches = []
        for match in matches_in_chunk:
            if not merged_matches:
                merged_matches.append(match)
            else:
                last = merged_matches[-1]
                if match['start'] <= last['end']:
                    # Merge
                    last['end'] = max(last['end'], match['end'])
                    last['is_current'] = last['is_current'] or match['is_current']
                else:
                    merged_matches.append(match)
        
        # Khi có search: không apply suspect color (tránh HTML lồng nhau bị vỡ khi cắt text)
        # Search highlight đã dùng background-color riêng, đủ nổi bật

        # Render từng phần
        parts = []
        last_end = 0

        for match in merged_matches:
            # Phần trước match
            if match['start'] > last_end:
                pre_text = display_text[last_end:match['start']]
                parts.append(pre_text)

            # Phần match
            match_text = display_text[match['start']:match['end']]
            if match['is_current']:
                # Match hiện tại - màu cam đậm
                parts.append(f"<span style='background-color: {COLORS['search_current']}; color: {COLORS['text_dark']}; padding: 1px 2px; border-radius: 2px; font-weight: bold;'>{match_text}</span>")
            else:
                # Các matches khác - màu cam nhạt
                parts.append(f"<span style='background-color: {COLORS['search_match']}; color: {COLORS['text_dark']}; padding: 1px 2px; border-radius: 2px;'>{match_text}</span>")

            last_end = match['end']

        # Phần còn lại sau match cuối
        if last_end < len(display_text):
            post_text = display_text[last_end:]
            parts.append(post_text)

        # Audio highlight cho toàn chunk nếu cần
        is_audio_highlight = (self.current_highlight_index == anchor_id or
                              self.current_highlight_partner_index == anchor_id)
        if is_audio_highlight:
            return f"<a href='s_{anchor_id}' style='color: {COLORS['text_dark']}; text-decoration: none; background-color: {COLORS['highlight']}; padding: 2px 4px; border-radius: 3px; border: 1px solid {COLORS['highlight']};'>{''.join(parts)}</a>"
        else:
            return f"<a href='s_{anchor_id}' style='color: {COLORS['text_primary']}; text-decoration: none;'>{''.join(parts)}</a>"

    def _do_render(self):
        if not self.segments:
            return

        if getattr(self, 'has_speaker_diarization', False):
            self._do_render_speaker_view()
            return

        highlight_changed = (
            self.current_highlight_index != getattr(self, '_last_rendered_highlight', -1) or
            self.current_highlight_partner_index != getattr(self, '_last_rendered_partner', -1))
        self._last_rendered_highlight = self.current_highlight_index
        self._last_rendered_partner = self.current_highlight_partner_index

        para_boundaries = set()
        if self.paragraphs:
            sent_idx = 0
            total_para_sentences = 0
            for para in self.paragraphs:
                if sent_idx > 0:
                    para_boundaries.add(sent_idx)
                num_sentences = len(para.get('sentences', []))
                sent_idx += num_sentences
                total_para_sentences += num_sentences
            
            if total_para_sentences != len(self.segments):
                para_boundaries = set()

        html_content = f"<html><body><p style='font-size:14px; line-height:1.3; color:{COLORS['text_primary']};'>"
        
        for i, seg in enumerate(self.segments):
            # Thêm anchor cho segment để scroll khi tìm kiếm
            html_content += f"<a name='seg_{i}'></a>"
            
            if i in para_boundaries:
                html_content += "<br>"
            
            partials = seg.get('partials', [])
            
            if partials:
                # Render theo từng partial chunk (giống Tab Live)
                full_text = seg.get('text', '')
                search_pos = 0  # Vị trí tìm kiếm trong full_text
                
                for chunk_idx, partial in enumerate(partials):
                    chunk_text = partial.get('text', '')
                    if not chunk_text:
                        continue
                    
                    # Tìm vị trí của partial trong full_text
                    chunk_start_pos = full_text.find(chunk_text, search_pos)
                    if chunk_start_pos == -1:
                        chunk_start_pos = search_pos  # Fallback
                    
                    anchor_id = 1000000 + i * 1000 + chunk_idx
                    
                    # Sử dụng hàm mới để render với search highlight
                    html_content += self._render_text_with_search_highlight(
                        chunk_text, anchor_id, i, chunk_start_pos
                    ) + " "
                    
                    # Cập nhật vị trí tìm kiếm tiếp theo
                    search_pos = chunk_start_pos + len(chunk_text)
            else:
                # Fallback: render toàn câu
                text = seg.get('text', '')
                anchor_id = 1000000 + i * 1000
                
                # Sử dụng hàm mới để render với search highlight
                html_content += self._render_text_with_search_highlight(
                    text, anchor_id, i, 0
                ) + " "
            
        html_content += "</p></body></html>"
        
        scrollbar = self.text_output.verticalScrollBar()
        current_scroll = scrollbar.value()

        # Disable updates to prevent flickering/jumping to top
        self.text_output.setUpdatesEnabled(False)
        self.text_output.setHtml(html_content)

        if current_scroll > 0:
            # Giữ nguyên vị trí scroll — không auto-scroll khi highlight thay đổi
            self._scroll_attempts = 0
            def restore_scroll():
                self._scroll_attempts += 1
                scrollbar.setValue(current_scroll)
                if scrollbar.maximum() < current_scroll and self._scroll_attempts < 50:
                    QTimer.singleShot(10, restore_scroll)
                else:
                    self.text_output.setUpdatesEnabled(True)
            restore_scroll()
        else:
            self.text_output.setUpdatesEnabled(True)

    def _merge_speaker_segments(self, segments, max_gap_sec=2.0):
        if not segments:
            return []
        
        sorted_segs = sorted(segments, key=lambda x: x.get('start', 0))
        
        merged = []
        current_group = [sorted_segs[0]]
        current_speaker = sorted_segs[0].get('speaker', 'Người nói 1')
        
        for seg in sorted_segs[1:]:
            speaker = seg.get('speaker', '') or 'Chưa gán'
            prev_end = current_group[-1].get('end', 0)
            curr_start = seg.get('start', 0)
            
            gap = curr_start - prev_end
            
            should_merge = False
            if speaker == current_speaker:
                if gap <= max_gap_sec:
                    should_merge = True
            
            if should_merge:
                current_group.append(seg)
            else:
                sentences = []
                for s in current_group:
                    sentences.append({
                        'index': s.get('index', 0),
                        'text': s.get('text', '').strip(),
                        'start': s.get('start', 0),
                        'end': s.get('end', 0)
                    })
                merged.append({
                    'speaker': current_speaker,
                    'speaker_id': current_group[0].get('speaker_id', 0),
                    'sentences': sentences,
                    'start': current_group[0].get('start', 0),
                    'end': current_group[-1].get('end', 0),
                    'first_index': current_group[0].get('index', 0),
                    'indices': [s.get('index', i) for i, s in enumerate(current_group)]
                })
                current_group = [seg]
                current_speaker = speaker
        
        if current_group:
            sentences = []
            for s in current_group:
                sentences.append({
                    'index': s.get('index', 0),
                    'text': s.get('text', '').strip(),
                    'start': s.get('start', 0),
                    'end': s.get('end', 0)
                })
            merged.append({
                'speaker': current_speaker,
                'speaker_id': current_group[0].get('speaker_id', 0),
                'sentences': sentences,
                'start': current_group[0].get('start', 0),
                'end': current_group[-1].get('end', 0),
                'first_index': current_group[0].get('index', 0),
                'indices': [s.get('index', i) for i, s in enumerate(current_group)]
            })
        
        MAX_GAP_FILL = 5.0
        if len(merged) > 1:
            for i in range(len(merged) - 1):
                current_end = merged[i]['end']
                next_start = merged[i + 1]['start']
                gap = next_start - current_end
                
                if gap > 0:
                    extension = min(gap, MAX_GAP_FILL)
                    merged[i]['end'] = current_end + extension
        
        return merged

    def _do_render_speaker_view(self):
        highlight_changed = (
            self.current_highlight_index != getattr(self, '_last_rendered_highlight', -1) or
            self.current_highlight_partner_index != getattr(self, '_last_rendered_partner', -1))
        self._last_rendered_highlight = self.current_highlight_index
        self._last_rendered_partner = self.current_highlight_partner_index

        self._block_render_count = 0
        self.merged_speaker_blocks = []
        text_color = COLORS['text_primary']
        html_content = f"<html><body style='font-size:14px; line-height:1.6; color:{text_color};'>"
        
        segments_with_idx = [{**seg, 'index': i} for i, seg in enumerate(self.segments)]
        
        merged_segments = self._merge_speaker_segments(segments_with_idx, max_gap_sec=2.0)
        
        current_speaker = None
        current_blocks = []
        speaker_block_count = 0
        
        for seg in merged_segments:
            speaker = seg.get('speaker', '') or 'Chưa gán'
            
            if speaker != current_speaker:
                speaker_block_count += 1
                if current_blocks:
                    block_render_count = getattr(self, '_block_render_count', 0) + 1
                    self._block_render_count = block_render_count
                    
                    block_info = {
                        'speaker': current_speaker,
                        'sentences': [],
                        'start': current_blocks[0].get('start', 0),
                        'end': current_blocks[-1].get('end', 0)
                    }
                    for block in current_blocks:
                        block_info['sentences'].extend(block.get('sentences', []))
                    self.merged_speaker_blocks.append(block_info)
                    block_idx = len(self.merged_speaker_blocks) - 1
                    
                    speaker_id = current_blocks[0].get('speaker_id', 0) if current_blocks else 0
                    speaker_id_str = str(speaker_id)
                    
                    # Display name resolution
                    if speaker_id_str in self.speaker_name_mapping:
                        display_name = self.speaker_name_mapping[speaker_id_str]
                    else:
                        display_name = current_speaker
                    display_name_safe = display_name.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                    if DEBUG_LOGGING:
                        print(f"[RENDER DEBUG] Block {block_idx}: speaker_id={speaker_id}({type(speaker_id).__name__}), speaker_id_str='{speaker_id_str}', current_speaker='{current_speaker}', display_name='{display_name}', mapping={self.speaker_name_mapping}")

                    spk_color = speaker_theme_color(self.speaker_colors.get(speaker_id_str, COLORS['accent']))
                    html_content += f"<div style='padding: 4px 10px; background-color: {COLORS['bg_elevated']}; border-left: 3px solid {spk_color}; border-radius: 0 4px 4px 0;'>"

                    if self.check_show_speaker_labels.isChecked():
                        anchor_style = f"text-decoration:none; color:{spk_color}; cursor:pointer;"
                        html_content += f"<div style='font-weight:bold; margin-bottom:2px; font-size:13px;'><a href='spk_{speaker_id_str}_{block_idx}' style='{anchor_style}'>{display_name_safe}</a>:</div>"

                    html_content += f"<div style='text-align: justify; line-height:1.6;'>"

                    for block in current_blocks:
                        for sent in block.get('sentences', []):
                            sent_idx = sent.get('index', 0)
                            text = sent.get('text', '').strip()
                            
                            if not text:
                                continue
                            
                            # Thêm anchor cho segment để scroll khi tìm kiếm
                            html_content += f"<a name='seg_{sent_idx}'></a>"
                            
                            # Render theo partial chunks (giống _do_render)
                            seg_data = self.segments[sent_idx] if sent_idx < len(self.segments) else None
                            partials = seg_data.get('partials', []) if seg_data else []
                            
                            if partials:
                                full_text = seg_data.get('text', '') if seg_data else ''
                                search_pos = 0
                                
                                for chunk_idx, partial in enumerate(partials):
                                    chunk_text = partial.get('text', '')
                                    if not chunk_text:
                                        continue
                                    
                                    # Tìm vị trí của partial trong full_text
                                    chunk_start_pos = full_text.find(chunk_text, search_pos)
                                    if chunk_start_pos == -1:
                                        chunk_start_pos = search_pos
                                    
                                    anchor_id = 1000000 + sent_idx * 1000 + chunk_idx
                                    html_content += self._render_text_with_search_highlight(
                                        chunk_text, anchor_id, sent_idx, chunk_start_pos
                                    ) + " "
                                    search_pos = chunk_start_pos + len(chunk_text)
                            else:
                                anchor_id = 1000000 + sent_idx * 1000
                                html_content += self._render_text_with_search_highlight(
                                    text, anchor_id, sent_idx, 0
                                ) + " "
                    
                    html_content += "</div></div><div style='height:14px;'></div>"

                current_speaker = speaker
                current_blocks = []

            current_blocks.append(seg)
        
        if current_blocks:
            block_render_count = getattr(self, '_block_render_count', 0) + 1
            self._block_render_count = block_render_count
            
            block_info = {
                'speaker': current_speaker,
                'sentences': [],
                'start': current_blocks[0].get('start', 0),
                'end': current_blocks[-1].get('end', 0)
            }
            for block in current_blocks:
                block_info['sentences'].extend(block.get('sentences', []))
            self.merged_speaker_blocks.append(block_info)
            block_idx = len(self.merged_speaker_blocks) - 1
            
            speaker_id = current_blocks[0].get('speaker_id', 0) if current_blocks else 0
            speaker_id_str = str(speaker_id)
            
            # Display name resolution
            if speaker_id_str in self.speaker_name_mapping:
                display_name = self.speaker_name_mapping[speaker_id_str]
            else:
                display_name = current_speaker
            display_name_safe = display_name.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

            spk_color = speaker_theme_color(self.speaker_colors.get(speaker_id_str, COLORS['accent']))
            html_content += f"<div style='padding: 4px 10px; background-color: {COLORS['bg_elevated']}; border-left: 3px solid {spk_color}; border-radius: 0 4px 4px 0;'>"

            if self.check_show_speaker_labels.isChecked():
                anchor_style = f"text-decoration:none; color:{spk_color}; cursor:pointer;"
                html_content += f"<div style='font-weight:bold; margin-bottom:2px; font-size:13px;'><a href='spk_{speaker_id_str}_{block_idx}' style='{anchor_style}'>{display_name_safe}</a>:</div>"

            html_content += f"<div style='text-align: justify; line-height:1.6;'>"

            for block in current_blocks:
                for sent in block.get('sentences', []):
                    sent_idx = sent.get('index', 0)
                    text = sent.get('text', '').strip()
                    
                    if not text:
                        continue
                    
                    # Thêm anchor cho segment để scroll khi tìm kiếm
                    html_content += f"<a name='seg_{sent_idx}'></a>"
                    
                    # Render theo partial chunks (giống _do_render)
                    seg_data = self.segments[sent_idx] if sent_idx < len(self.segments) else None
                    partials = seg_data.get('partials', []) if seg_data else []
                    
                    if partials:
                        full_text = seg_data.get('text', '') if seg_data else ''
                        search_pos = 0
                        
                        for chunk_idx, partial in enumerate(partials):
                            chunk_text = partial.get('text', '')
                            if not chunk_text:
                                continue
                            
                            # Tìm vị trí của partial trong full_text
                            chunk_start_pos = full_text.find(chunk_text, search_pos)
                            if chunk_start_pos == -1:
                                chunk_start_pos = search_pos
                            
                            anchor_id = 1000000 + sent_idx * 1000 + chunk_idx
                            html_content += self._render_text_with_search_highlight(
                                chunk_text, anchor_id, sent_idx, chunk_start_pos
                            ) + " "
                            search_pos = chunk_start_pos + len(chunk_text)
                    else:
                        anchor_id = 1000000 + sent_idx * 1000
                        html_content += self._render_text_with_search_highlight(
                            text, anchor_id, sent_idx, 0
                        ) + " "
            
            html_content += "</div></div>"
        
        html_content += "</body></html>"
        
        scrollbar = self.text_output.verticalScrollBar()
        current_scroll = scrollbar.value()

        # Disable updates to prevent flickering/jumping to top
        self.text_output.setUpdatesEnabled(False)
        self.text_output.setHtml(html_content)

        if current_scroll > 0:
            # Giữ nguyên vị trí scroll — không auto-scroll khi highlight thay đổi
            attempts = [0]
            def restore_scroll():
                attempts[0] += 1
                scrollbar.setValue(current_scroll)
                if scrollbar.maximum() < current_scroll and attempts[0] < 50:
                    QTimer.singleShot(10, restore_scroll)
                else:
                    self.text_output.setUpdatesEnabled(True)
            restore_scroll()
        else:
            self.text_output.setUpdatesEnabled(True)

    def display_raw_speaker_segments(self, speaker_segments, final_segments=None):
        if not speaker_segments:
            self.text_speaker_raw_output.setPlainText("Không có dữ liệu phân tách Người nói.")
            return

        def fmt_time(t):
            m = int(t // 60)
            s = t % 60
            return f"{m:02d}:{s:05.2f}"

        lines = []

        model_id = self.combo_speaker_model.currentData() if hasattr(self, 'combo_speaker_model') else None
        model_info = SPEAKER_EMBEDDING_MODELS.get(model_id, {}) if model_id else {}
        model_name = model_info.get("name", "Unknown")
        model_size = model_info.get("size", "Unknown")

        # ═══ FINAL (sau post-processing) ═══
        if final_segments:
            lines.append("=" * 70)
            lines.append("KẾT QUẢ HIỂN THỊ FINAL (sau NaturalTurn post-processing)")
            lines.append("=" * 70)
            lines.append(f"Model: {model_name}")
            lines.append("")

            # Group consecutive segments by speaker
            final_sorted = sorted(final_segments, key=lambda x: x.get('start', 0))
            groups = []
            current_spk = None
            current_start = 0
            current_end = 0
            for seg in final_sorted:
                spk = seg.get('speaker', seg.get('speaker_id', 'Unknown'))
                if isinstance(spk, int):
                    spk = f"Người nói {spk + 1}"
                if spk == current_spk:
                    current_end = seg.get('end', 0)
                else:
                    if current_spk is not None:
                        groups.append((current_spk, current_start, current_end))
                    current_spk = spk
                    current_start = seg.get('start', 0)
                    current_end = seg.get('end', 0)
            if current_spk is not None:
                groups.append((current_spk, current_start, current_end))

            n_final_spk = len(set(g[0] for g in groups))
            lines.append(f"Tổng: {len(groups)} lượt nói, {n_final_spk} người nói")
            lines.append("")
            lines.append(f"{'#':<4} {'Người nói':<14} {'Bắt đầu':<12} {'Kết thúc':<12} {'Thời gian':<10}")
            lines.append("-" * 70)

            for i, (spk, start, end) in enumerate(groups, 1):
                dur = end - start
                lines.append(f"{i:<4} {spk:<14} {fmt_time(start):<12} {fmt_time(end):<12} {dur:>6.2f}s")

            lines.append("")
            lines.append("")

        # ═══ RAW (trước post-processing) ═══
        lines.append("=" * 70)
        lines.append("KẾT QUẢ PHÂN TÁCH NGƯỜI NÓI (RAW)")
        lines.append("=" * 70)

        lines.append(f"Model: {model_name} ({model_size})")
        lines.append(f"Tổng số đoạn: {len(speaker_segments)}")
        lines.append("")

        lines.append(f"{'#':<4} {'Người nói':<14} {'Bắt đầu':<12} {'Kết thúc':<12} {'Thời gian':<10}")
        lines.append("-" * 70)

        sorted_segments = sorted(speaker_segments, key=lambda x: x.get('start', 0))

        for i, seg in enumerate(sorted_segments, 1):
            speaker = seg.get('speaker', 'Unknown')
            start = seg.get('start', 0)
            end = seg.get('end', 0)
            duration = end - start
            lines.append(f"{i:<4} {speaker:<14} {fmt_time(start):<12} {fmt_time(end):<12} {duration:>6.2f}s")

        lines.append("=" * 70)

        self.text_speaker_raw_output.setPlainText("\n".join(lines))

    def rerun_speaker_diarization(self):
        if not self.selected_file or not self.segments:
            QMessageBox.warning(self.window(), "Thiếu dữ liệu", 
                "Vui lòng xử lý file âm thanh trước khi chạy speaker diarization.")
            return
        
        if not DIARIZATION_AVAILABLE:
            QMessageBox.critical(self.window(), "Lỗi", "Speaker diarization không khả dụng.")
            return

        # KHÔNG xóa mapping/màu cũ ở đây nữa — chỉ xóa khi chạy mới THÀNH CÔNG
        # (trong on_diarization_finished). Tránh mất tên khi chạy lỗi/hủy.

        reply = QMessageBox.question(self.window(), "Xác nhận",
                                   "Bạn có chắc chắn muốn chạy lại phân đoạn Người nói?\n"
                                   "Quá trình này có thể mất vài phút.",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
                                   QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.No:
            return
        
        self.btn_rerun_diarization.setEnabled(False)
        self.btn_process.setEnabled(False)
        self.current_progress_text = "Đang chạy speaker diarization..."
        self.start_spinner()
        self.progress_bar.setValue(0)
        
        num_speakers = -1 if self.spin_num_speakers.currentIndex() == 0 else int(self.spin_num_speakers.currentText())
        speaker_model_id = self.combo_speaker_model.currentData()
        
        # Sử dụng WAV cache nếu có để xử lý nhanh hơn và nhất quán
        audio_file_for_diarization = self.selected_file
        if self.selected_file in self._playback_cache:
            cached_wav = self._playback_cache[self.selected_file]
            if os.path.exists(cached_wav):
                audio_file_for_diarization = cached_wav
                print(f"[Diarization] Using cached WAV: {cached_wav}")
        
        self.diarization_thread = SpeakerDiarizationThread(
            audio_file=audio_file_for_diarization,
            segments=self.segments,
            speaker_model_id=speaker_model_id,
            num_speakers=num_speakers,
            num_threads=self.slider_threads.value(),
            threshold=self.slider_diarization_threshold.value() / 100.0
        )
        self.diarization_thread.progress.connect(self.update_progress)
        self.diarization_thread.finished.connect(self.on_diarization_finished)
        self.diarization_thread.error.connect(self.on_diarization_error)
        self.diarization_thread.start()

    def on_diarization_finished(self, speaker_segments_raw, elapsed_time, merged_segments):
        self.speaker_segments_raw = speaker_segments_raw
        self.has_speaker_diarization = True

        # Speaker ID có thể thay đổi sau phân đoạn lại → chỉ khi chạy THÀNH CÔNG
        # mới xóa mapping/màu cũ (trước đây bị xóa ngay khi bấm chạy, chạy lỗi là mất tên)
        self.speaker_name_mapping = {}
        self.speaker_colors = {}
        self.block_speaker_names = {}
        self.custom_speaker_names = set()
        self.speaker_matches = {}
        self._spk_sample_cache = {}
        self._clear_speaker_edit_history()

        if merged_segments:
            self.segments = merged_segments
            # Sort segments theo thớigian để đảm bảo index khớp với thứ tự hiển thị
            self.segments.sort(key=lambda x: x.get('start', 0))
            if self.paragraphs:
                # Tính time-range cho mỗi paragraph
                para_ranges = []
                for para in self.paragraphs:
                    sents = para.get('sentences', [])
                    if sents:
                        p_start = min(s.get('start', 0) for s in sents)
                        p_end = max(s.get('end', 0) for s in sents)
                        para_ranges.append((p_start, p_end))
                    else:
                        para_ranges.append((0, 0))

                # Gán segments mới vào paragraph theo time overlap
                new_para_sents_list = [[] for _ in self.paragraphs]
                for seg in merged_segments:
                    seg_mid = (seg.get('start', 0) + seg.get('end', 0)) / 2
                    best_pi = 0
                    best_dist = float('inf')
                    for pi, (p_start, p_end) in enumerate(para_ranges):
                        if p_start <= seg_mid <= p_end:
                            best_pi = pi
                            best_dist = 0
                            break
                        dist = min(abs(seg_mid - p_start), abs(seg_mid - p_end))
                        if dist < best_dist:
                            best_dist = dist
                            best_pi = pi
                    new_para_sents_list[best_pi].append(seg)

                new_paragraphs = []
                for sents in new_para_sents_list:
                    if sents:
                        new_paragraphs.append({
                            'text': ' '.join(s.get('text', '') for s in sents),
                            'sentences': sents
                        })
                self.paragraphs = new_paragraphs
        
        self.stop_spinner()
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"Hoàn thành ({elapsed_time:.1f}s)")
        
        self.display_raw_speaker_segments(speaker_segments_raw, merged_segments)
        self.render_text_content(immediate=True)

        # Trích mẫu hồ sơ nền (worker) + tự điền tên nếu khớp hồ sơ đã lưu
        self._maybe_prepare_profile_samples()

        self.btn_rerun_diarization.setEnabled(True)
        self.btn_process.setEnabled(True)
        
        model_id = self.combo_speaker_model.currentData()
        model_info = SPEAKER_EMBEDDING_MODELS.get(model_id, {})
        model_name = model_info.get("name", model_id)
        model_size = model_info.get("size", "Unknown")
        
        p_win = None if self.window().isMinimized() or self.window().isHidden() else self.window()
        QMessageBox.information(p_win, "Hoàn thành Speaker Diarization", 
            f"Đã chạy xong!\n\n"
            f"Model: {model_name}\n"
            f"Kích thước: {model_size}\n"
            f"Thớ gian xử lý: {elapsed_time:.2f}s\n"
            f"Số đoạn phát hiện: {len(speaker_segments_raw)}")
        
        self.tab_widget.setCurrentIndex(1)

    def on_diarization_error(self, error_msg):
        self.stop_spinner()
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Lỗi!")
        
        self.btn_rerun_diarization.setEnabled(True)
        self.btn_process.setEnabled(True)
        
        p_win = None if self.window().isMinimized() or self.window().isHidden() else self.window()
        QMessageBox.critical(p_win, "Lỗi Speaker Diarization", 
            f"Có lỗi xảy ra:\n{error_msg[:500]}")

    def on_error(self, err_msg):
        self.stop_spinner()
        self.progress_bar.setFormat("✗ Lỗi!")
        self.toggle_inputs(True)
        p_win = None if self.window().isMinimized() or self.window().isHidden() else self.window()
        QMessageBox.critical(p_win, "Lỗi xử lý", f"Đã có lỗi xảy ra:\n{err_msg}")

    def toggle_inputs(self, enable):
        self.btn_process.setEnabled(enable and self.selected_file is not None)
        self.drop_label.setEnabled(enable)
        self.config_content.setEnabled(enable)
        if not enable:
            self.drop_label.setStyleSheet(self.drop_label.styleSheet().replace(COLORS['bg_elevated'], COLORS['text_secondary']))
        else:
            self.drop_label.setStyleSheet(f"""
                QLabel {{
                    border: 2px dashed {COLORS['border_light']};
                    border-radius: 8px;
                    background-color: {COLORS['bg_input']};
                    color: {COLORS['text_primary']};
                    font-size: 13px;
                    padding: 10px;
                }}
                QLabel:hover {{
                    border-color: {COLORS['accent']};
                    background-color: {COLORS['bg_elevated']};
                }}
            """)

    def toggle_playback(self):
        state = self.player.playbackState()
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        else:
            self.player.play()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))

    def on_player_duration_changed(self, duration):
        self.player_duration = duration
        self.slider_seek.setRange(0, duration)
        self.label_time.setText(f"00:00 / {self.fmt_ms(duration)}")

    def on_player_position_changed(self, position):
        if not self.slider_seek.isSliderDown():
            self.slider_seek.setValue(position)
        
        self.label_time.setText(f"{self.fmt_ms(position)} / {self.fmt_ms(self.player_duration)}")
        
        if not self.segments:
            return
        
        # Skip auto-highlight nếu user vừa click thủ công trong 500ms qua
        import time
        if hasattr(self, '_user_clicked_timestamp') and self._user_clicked_timestamp > 0:
            elapsed = time.time() * 1000 - self._user_clicked_timestamp
            if elapsed < 500:
                return
        
        current_sec = position / 1000.0
        
        # Tìm segment phù hợp nhất với current_time
        # Ưu tiên: 
        # 1. Segment có chứa current_time (start <= current <= end)
        #    - Nếu có overlap (nhiều segment chứa current_time), ưu tiên segment có start_time gần với current_time nhất
        # 2. Nếu không có segment nào chứa current_time, tìm segment có start_time gần nhất trong tương lai
        
        candidates = []  # Các segment chứa current_time
        future_candidates = []  # Các segment trong tương lai
        
        for i, seg in enumerate(self.segments):
            seg_start = seg.get('start', seg.get('start_time', 0))
            seg_end = seg.get('end', seg_start + 1.0)
            
            if seg_start <= current_sec <= seg_end:
                # Segment này chứa current_time
                candidates.append((i, seg_start, seg_end))
            elif seg_start > current_sec:
                # Segment trong tương lai
                future_candidates.append((i, seg_start, seg_end))
        
        best_idx = -1
        
        if candidates:
            # Ưu tiên segment có start_time gần với current_time nhất (segment mới bắt đầu)
            # Nếu current_time nằm trong khoảng 3 giây đầu của segment, ưu tiên segment đó
            best_candidate = None
            min_start_diff = float('inf')
            
            for idx, start, end in candidates:
                # Tính khoảng cách từ start_time đến current_time
                start_diff = current_sec - start
                
                # Ưu tiên segment mới bắt đầu (start_diff nhỏ) nhưng vẫn trong vòng 5 giây đầu
                if start_diff <= 5.0 and start_diff < min_start_diff:
                    min_start_diff = start_diff
                    best_candidate = idx
            
            # Nếu không có segment nào trong vòng 5 giây đầu, chọn segment có end_time xa nhất
            if best_candidate is None:
                max_end = -1
                for idx, start, end in candidates:
                    if end > max_end:
                        max_end = end
                        best_candidate = idx
            
            best_idx = best_candidate
            
        elif future_candidates:
            # Không có segment nào chứa current_time, chọn segment có start_time gần nhất
            min_future_distance = float('inf')
            for idx, start, end in future_candidates:
                distance = start - current_sec
                if distance < min_future_distance:
                    min_future_distance = distance
                    best_idx = idx
        
        # Tính anchor_id từ best_idx
        if best_idx != -1:
            best_anchor = 1000000 + best_idx * 1000

            # Phân giải đến mức partial chunk nếu có
            seg = self.segments[best_idx]
            partials = seg.get('partials', [])
            if partials:
                best_chunk_idx = len(partials) - 1
                for chunk_idx, partial in enumerate(partials):
                    if partial.get('timestamp', 0) > current_sec:
                        best_chunk_idx = chunk_idx
                        break
                best_anchor += best_chunk_idx

            # Dual-highlight cho overlap region: nếu best segment có overlap=True,
            # tìm partner segment (cùng time range, speaker khác, overlap=True) để
            # highlight đồng thời cả 2 dòng text.
            partner_anchor = self._find_overlap_partner(best_idx)

            if (best_anchor != self.current_highlight_index or
                    partner_anchor != self.current_highlight_partner_index):
                self.highlight_segment(best_anchor, partner_anchor)

    def _find_overlap_partner(self, seg_idx):
        """Tìm partner segment cho dual-highlight overlap region.

        Return anchor_id của partner (int) hoặc -1 nếu segment không phải overlap
        hoặc không tìm thấy partner.

        Partner = segment cùng (start, end, overlap=True) nhưng speaker_id khác.
        """
        if not (0 <= seg_idx < len(self.segments)):
            return -1
        seg = self.segments[seg_idx]
        if not seg.get('overlap', False):
            return -1
        s_start = seg.get('start', seg.get('start_time', 0))
        s_end = seg.get('end', s_start)
        s_spk = seg.get('speaker_id', -1)
        for j, other in enumerate(self.segments):
            if j == seg_idx:
                continue
            if not other.get('overlap', False):
                continue
            o_start = other.get('start', other.get('start_time', 0))
            o_end = other.get('end', o_start)
            o_spk = other.get('speaker_id', -1)
            # Match same time window (tolerance 0.05s) + different speaker
            if (abs(o_start - s_start) < 0.05 and abs(o_end - s_end) < 0.05
                    and o_spk != s_spk):
                # Partner anchor: dùng chunk_idx=0 (partials của overlap chỉ có 1 entry)
                return 1000000 + j * 1000
        return -1

    def fmt_ms(self, ms):
        s = int(ms / 1000)
        m = int(s / 60)
        s = s % 60
        return f"{m:02}:{s:02}"

    def highlight_segment(self, idx, partner_idx=-1):
        """Update highlight. `partner_idx` cho overlap dual-highlight (nếu có).
        Pass -1 nếu không phải overlap hoặc không có partner.
        """
        if idx == self.current_highlight_index and partner_idx == self.current_highlight_partner_index:
            return
        self.current_highlight_index = idx
        self.current_highlight_partner_index = partner_idx
        self.pending_highlight_idx = idx
        self.render_debounce_timer.stop()
        self.render_debounce_timer.start(50)

    def set_position(self, position):
        self.player.setPosition(position)

    def _on_slider_released(self):
        """Xử lý khi user click vào groove hoặc thả handle sau khi kéo."""
        self.player.setPosition(self.slider_seek.value())

    def seek_to_sentence(self, idx):
        """Click-to-seek: hỗ trợ cả partial anchor (1000000+) và legacy index"""
        timestamp_sec = None
        if DEBUG_LOGGING:
            print(f"[seek_to_sentence] idx={idx}")
        
        if idx >= 1000000:
            # Partial chunk anchor: 1000000 + seg_idx * 1000 + chunk_idx
            adjusted = idx - 1000000
            seg_idx = adjusted // 1000
            chunk_idx = adjusted % 1000
            if DEBUG_LOGGING:
                print(f"[seek_to_sentence] Partial anchor: seg_idx={seg_idx}, chunk_idx={chunk_idx}, total_segments={len(self.segments)}")
            
            if 0 <= seg_idx < len(self.segments):
                seg = self.segments[seg_idx]
                partials = seg.get('partials', [])
                if DEBUG_LOGGING:
                    print(f"[seek_to_sentence] Segment text='{seg.get('text', '')[:40]}', start={seg.get('start', 0):.2f}, partials={len(partials)}")
                if partials and chunk_idx < len(partials):
                    clicked_partial = partials[chunk_idx]
                    if chunk_idx == 0:
                        # Chunk đầu: seek tới start_time của segment
                        timestamp_sec = seg.get('start', seg.get('start_time', partials[0]['timestamp']))
                    else:
                        # Chunk sau: seek tới timestamp của chunk trước (= bắt đầu chunk này)
                        timestamp_sec = partials[chunk_idx - 1]['timestamp']
                    if DEBUG_LOGGING:
                        print(f"[seek_to_sentence] -> chunk '{clicked_partial['text'][:30]}' ts={clicked_partial['timestamp']:.2f}, seek_to={timestamp_sec:.2f}s")
                else:
                    # Fallback: seek tới start của segment
                    timestamp_sec = seg.get('start', seg.get('start_time', 0))
                    if DEBUG_LOGGING:
                        print(f"[seek_to_sentence] -> FALLBACK seek_to={timestamp_sec:.2f}s")
        else:
            # Legacy: segment index trực tiếp
            if 0 <= idx < len(self.segments):
                seg = self.segments[idx]
                timestamp_sec = seg.get('start', seg.get('start_time', 0))
                if DEBUG_LOGGING:
                    print(f"[seek_to_sentence] -> Legacy seek_to={timestamp_sec:.2f}s")
        
        if timestamp_sec is not None:
            import time
            self._user_clicked_timestamp = time.time() * 1000

            self.current_highlight_index = idx
            # Khi click manual, compute partner cho overlap segment
            seg_idx_only = (idx - 1000000) // 1000 if idx >= 1000000 else idx
            self.current_highlight_partner_index = self._find_overlap_partner(seg_idx_only)
            self.player.setPosition(int(timestamp_sec * 1000))
            if DEBUG_LOGGING:
                print(f"[seek_to_sentence] setPosition({int(timestamp_sec * 1000)}ms)")
            self.render_text_content(immediate=True)
    
    def on_speaker_label_clicked(self, speaker_id, block_index):
        """Xử lý khi click vào tên Người nói"""
        if DEBUG_LOGGING:
            print(f"\n[RENAME DEBUG] === on_speaker_label_clicked ===")
            print(f"[TAB_FILE][RENAME] === SPEAKER CLICKED === id={speaker_id}, block={block_index}")
            print(f"[RENAME DEBUG] speaker_id from anchor = '{speaker_id}' (type={type(speaker_id).__name__})")
            print(f"[RENAME DEBUG] block_index = {block_index}")
        
        # Convert to int  
        try:
            speaker_id_int = int(speaker_id)
        except (ValueError, TypeError):
            speaker_id_int = speaker_id
        if DEBUG_LOGGING:
            print(f"[RENAME DEBUG] speaker_id_int = {speaker_id_int} (type={type(speaker_id_int).__name__})")
        
        # Debug: show all unique speaker_ids in segments
        if self.segments:
            unique_ids = set()
            for seg in self.segments:
                sid = seg.get('speaker_id', '???')
                unique_ids.add((sid, type(sid).__name__))
            if DEBUG_LOGGING:
                print(f"[RENAME DEBUG] Unique speaker_ids in segments: {unique_ids}")
        
        # Tìm tên hiện tại
        current_name = None
        speaker_id_str = str(speaker_id)
        if speaker_id_str in self.speaker_name_mapping:
            current_name = self.speaker_name_mapping[speaker_id_str]
        
        if not current_name and self.segments:
            for seg in self.segments:
                if seg.get('speaker_id') == speaker_id_int:
                    current_name = seg.get('speaker', '')
                    break
        
        if not current_name:
            current_name = f"Người nói {speaker_id_int + 1}" if isinstance(speaker_id_int, int) else speaker_id
        
        if DEBUG_LOGGING:
            print(f"[RENAME DEBUG] current_name = '{current_name}'")
        
        # Collect all active speaker names to show in the list
        active_speaker_names = set(self.custom_speaker_names)
        if self.segments:
            for seg in self.segments:
                s_id_str = str(seg.get('speaker_id', 0))
                if s_id_str in self.speaker_name_mapping:
                    active_speaker_names.add(self.speaker_name_mapping[s_id_str])
                else:
                    active_speaker_names.add(seg.get('speaker', 'Người nói 1'))
                    
        current_color = self.speaker_colors.get(speaker_id_str)
        profile_ctx = self._build_speaker_profile_context(speaker_id_int)
        dialog = SpeakerRenameDialog(speaker_id_int, current_name, active_speaker_names, self,
                                     current_color=current_color, profile_context=profile_ctx)
        self._open_rename_dialog = dialog
        _accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._open_rename_dialog = None
        if _accepted:
            if profile_ctx is not None:
                new_name, apply_to_all, new_color, remember_voice = dialog.get_result_ext()
            else:
                new_name, apply_to_all, new_color = dialog.get_result()
                remember_voice = False
            # Ghi hồ sơ TRƯỚC khi chụp snapshot undo (snapshot = trạng thái TRƯỚC
            # thay đổi); gắn profile_write vào snapshot để Ctrl+Z gỡ đúng các mẫu
            # vừa chèn nếu gán nhầm.
            profile_write = None
            if remember_voice and apply_to_all and new_name:
                profile_write = self._save_speaker_profile_samples(
                    speaker_id_int, new_name, new_color, profile_ctx)
            if new_name or new_color or profile_write:
                pre_state = self._speaker_edit_snapshot()
                if profile_write:
                    pre_state['profile_write'] = profile_write
                self._push_speaker_undo_state(pre_state)
            # Lưu màu (dù có đổi tên hay không)
            if new_color:
                self.speaker_colors[speaker_id_str] = new_color
            if DEBUG_LOGGING:
                print(f"[RENAME DEBUG] new_name='{new_name}', apply_to_all={apply_to_all}")
            
            if new_name:
                if apply_to_all:
                    # === SỬA TẤT CẢ ===
                    self.merged_speaker_blocks = []
                    
                    sid_str = str(speaker_id_int)
                    self.speaker_name_mapping[sid_str] = new_name
                    self.custom_speaker_names.add(new_name)
                    
                    match_count = 0
                    total_count = len(self.segments)
                    for seg in self.segments:
                        seg_sid = seg.get('speaker_id')
                        if seg_sid == speaker_id_int:
                            seg['speaker'] = new_name
                            match_count += 1
                    if DEBUG_LOGGING:
                        print(f"[RENAME DEBUG] Matched {match_count}/{total_count} segments with speaker_id=={speaker_id_int}")
                        print(f"[RENAME DEBUG] speaker_name_mapping = {self.speaker_name_mapping}")
                else:
                    # === SỬA TÊN NÀY: Gán lại block cho speaker khác ===
                    # Tìm block range
                    block_start_idx = None
                    block_end_idx = None
                    
                    if hasattr(self, 'merged_speaker_blocks') and self.merged_speaker_blocks:
                        if 0 <= block_index < len(self.merged_speaker_blocks):
                            block_info = self.merged_speaker_blocks[block_index]
                            sentences = block_info.get('sentences', [])
                            if sentences:
                                indices = [s.get('index', 0) for s in sentences]
                                block_start_idx = min(indices)
                                block_end_idx = max(indices) + 1
                    
                    if block_start_idx is None:
                        current_block_idx = 0
                        prev_speaker = None
                        for i, seg in enumerate(self.segments):
                            seg_speaker = seg.get('speaker', '') or 'Chưa gán'
                            if i == 0 or seg_speaker != prev_speaker:
                                if i > 0:
                                    current_block_idx += 1
                                if current_block_idx == block_index:
                                    block_start_idx = i
                                elif current_block_idx == block_index + 1:
                                    block_end_idx = i
                                    break
                            prev_speaker = seg_speaker
                        if block_end_idx is None:
                            block_end_idx = len(self.segments)
                    
                    self.merged_speaker_blocks = []
                    self.custom_speaker_names.add(new_name)
                    
                    # Tìm speaker_id của target speaker (nếu đã có)
                    target_speaker_id = None
                    
                    # 1. Tìm trong mapping có tên đã sửa
                    for sid_str, mapped_name in self.speaker_name_mapping.items():
                        if mapped_name == new_name:
                            try:
                                target_speaker_id = int(sid_str)
                            except (ValueError, TypeError):
                                target_speaker_id = sid_str
                            break
                    
                    # 2. Tìm trong raw segments if not found
                    if target_speaker_id is None:
                        for seg in self.segments:
                            if seg.get('speaker') == new_name:
                                target_speaker_id = seg.get('speaker_id')
                                break
                    
                    # Nếu không tìm thấy → tạo ID mới = max + 1
                    if target_speaker_id is None:
                        all_ids = [seg.get('speaker_id', 0) for seg in self.segments 
                                   if isinstance(seg.get('speaker_id'), int)]
                        target_speaker_id = (max(all_ids) + 1) if all_ids else 0
                    
                    # Gán lại block cho speaker mới
                    if block_start_idx is not None and block_end_idx is not None:
                        for i in range(block_start_idx, min(block_end_idx, len(self.segments))):
                            self.segments[i]['speaker'] = new_name
                            self.segments[i]['speaker_id'] = target_speaker_id
                
                self._mark_speaker_edit_changed()
                self.render_text_content(immediate=True)
            else:
                # Chỉ đổi màu, không đổi tên → re-render
                self._mark_speaker_edit_changed()
                self.render_text_content(immediate=True)

    # ═══════════════════════ Hồ sơ giọng nói (speakers.db) ═══════════════════════

    def _speaker_profile_settings(self):
        """(sec, enabled, auto_label) từ config.ini [Speakers]."""
        sec = {}
        try:
            if self.main_window and hasattr(self.main_window, "config"):
                sec = self.main_window.config.get("Speakers", {}) or {}
        except Exception:
            sec = {}

        def _bool(key, default):
            return str(sec.get(key, str(default))).strip().lower() in ("1", "true", "yes", "on")

        return sec, _bool("enabled", True), _bool("auto_label", False)

    def _build_speaker_profile_context(self, speaker_id_int):
        """Context truyền vào SpeakerRenameDialog (None → dialog giữ nguyên hành vi cũ).

        Nếu người nói này chưa có cửa sổ mẫu hợp lệ (cache rỗng/hết hạn sau
        chỉnh sửa) mà audio còn truy cập được → tự trích nền CHO RIÊNG người
        đó thay vì khóa luôn checkbox "Nhớ giọng". sample_status mô tả trạng
        thái để dialog hiển thị nhãn trung thực."""
        sec, enabled, _auto = self._speaker_profile_settings()
        if not enabled:
            return None
        try:
            from core.speaker_profile import get_profile_db
            db = get_profile_db(sec.get("db_path", "data/speakers.db"))
        except Exception as e:
            print(f"[SpeakerProfile] open db failed: {e}")
            return None
        match_entry = (getattr(self, "speaker_matches", None) or {}).get(speaker_id_int) or {}
        windows = self._valid_profile_windows(speaker_id_int)
        has_samples = bool(windows) and db.writable

        # Trạng thái mẫu cho nhãn checkbox
        if has_samples:
            sample_status = "ok"
        elif not db.writable:
            sample_status = "db_readonly"
        elif not getattr(self, "has_speaker_diarization", False):
            sample_status = "no_diarization"
        elif self._start_speaker_window_extract(speaker_id_int):
            sample_status = "extracting"
        else:
            sample_status = "no_audio"

        return {
            "db": db,
            "db_path": sec.get("db_path", "data/speakers.db"),
            "suggestion": match_entry.get("suggestion"),
            "matched_profile_id": match_entry.get("profile_id"),
            "has_samples": has_samples,
            "n_samples": len(windows),
            "sample_status": sample_status,
            "saved_names": db.saved_names(),
        }

    def _start_speaker_window_extract(self, speaker_id_int):
        """Trích nền cửa sổ mẫu CHO MỘT người nói (cache thiếu hoặc hết hạn).

        Khác _maybe_prepare_profile_samples (chạy cả file khi cache rỗng hoàn
        toàn): chọn đúng segment của người này rồi trích — người nói chỉ có
        MỘT lượt dài vẫn đủ 1-3 cửa sổ mẫu. Trả True nếu đã/kẹt đang chạy."""
        _sec, enabled, _auto = self._speaker_profile_settings()
        if not enabled or not getattr(self, "has_speaker_diarization", False):
            return False
        if not getattr(self, "segments", None):
            return False
        if speaker_id_int in getattr(self, "_speaker_window_extract_ids", set()):
            return True  # worker cho người này đang chạy
        wav = self._playback_cache.get(self.selected_file) if self.selected_file else None
        if not wav or not os.path.exists(wav):
            return False
        spk_segments = [seg for seg in self.segments
                        if seg.get('speaker_id') == speaker_id_int]
        if not spk_segments:
            return False
        try:
            from core.speaker_enroll import compute_recording_id
            rid = compute_recording_id(self.selected_file)
            if rid:
                self.speaker_profile_recording_id = rid
                remember_recording_file(rid, os.path.abspath(self.selected_file))
        except Exception:
            pass
        self._speaker_window_extract_ids.add(speaker_id_int)
        thread = SpeakerSamplePrepareThread(wav, spk_segments, self)
        thread.samples_ready.connect(
            lambda samples, sid=speaker_id_int: self._on_speaker_windows_ready(sid, samples))
        self._speaker_window_extract_thread = thread  # giữ tham chiếu chống GC
        thread.start()
        return True

    def _on_speaker_windows_ready(self, speaker_id_int, samples):
        """Worker trích mẫu cho 1 người xong → nhập cache + refresh dialog."""
        ids = getattr(self, "_speaker_window_extract_ids", set())
        ids.discard(speaker_id_int)
        items = (samples or {}).get(speaker_id_int) or []
        if items:
            # Trích mới thắng cache cũ (cũ có thể lệch vị trí sau chỉnh sửa)
            self._spk_sample_cache[speaker_id_int] = items
        dlg = getattr(self, "_open_rename_dialog", None)
        if (dlg is not None and dlg.isVisible()
                and dlg.profile_context is not None
                and dlg.current_speaker_id == speaker_id_int):
            self._refresh_rename_dialog_profile(dlg)

    def _refresh_rename_dialog_profile(self, dlg):
        """Cập nhật checkbox "Nhớ giọng" của dialog rename đang mở theo cache."""
        ctx = dlg.profile_context
        wins = self._valid_profile_windows(dlg.current_speaker_id)
        has_samples = bool(wins) and ctx.get("db").writable
        ctx.update({
            "has_samples": has_samples,
            "n_samples": len(wins),
            "sample_status": "ok" if has_samples else "no_windows",
        })
        dlg.update_profile_state(ctx)

    def _valid_profile_windows(self, speaker_id_int):
        """Lọc cửa sổ mẫu cache: chỉ giữ cửa sổ NẰM TRỌN trong các khoảng audio
        hiện tại của speaker_id (sau tách/gộp/hoàn tác). Cửa sổ bị đường cắt
        đi xuyên qua → bị bỏ, không bao giờ lọt giọng A vào hồ sơ B."""
        cache = getattr(self, "_spk_sample_cache", None) or {}
        items = cache.get(speaker_id_int) or []
        if not items:
            return []
        intervals = []
        for seg in self.segments:
            if seg.get('speaker_id') == speaker_id_int:
                a = float(seg.get('start', seg.get('start_time', 0)) or 0)
                b = float(seg.get('end', 0) or 0)
                if b > a:
                    intervals.append([a, b])
        if not intervals:
            return []
        # gộp các khoảng liền nhau (cùng speaker, nghỉ ngắn) thành vùng lớn
        intervals.sort()
        merged = [intervals[0]]
        for a, b in intervals[1:]:
            if a <= merged[-1][1] + 0.6:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out = []
        for emb, t0, t1 in items:
            if t0 is None or t1 is None:
                continue
            for a, b in merged:
                if t0 >= a - 0.05 and t1 <= b + 0.05:
                    out.append((emb, t0, t1))
                    break
        return out

    def _save_speaker_profile_samples(self, speaker_id_int, new_name, new_color, profile_ctx):
        """Ghi mẫu giọng từ cache vào speakers.db (tức thì, không chạy model).

        Trả về profile_write cho undo, None nếu không ghi được.
        """
        db = (profile_ctx or {}).get("db")
        if db is None or not db.writable:
            self._show_profile_status("Đã đổi tên · speakers.db chỉ đọc, chưa nhớ giọng")
            return None
        windows = self._valid_profile_windows(speaker_id_int)
        if not windows:
            self._show_profile_status("Đã đổi tên · chưa đủ mẫu rõ để nhớ giọng")
            return None
        from core.speaker_profile import cluster_consistency
        embs = [w[0] for w in windows]
        _ok, kept_idx = cluster_consistency(embs)
        if not _ok:
            # cụm có 2 nhóm giọng mâu thuẫn (diarization gộp nhầm 2 người)
            # → không ghi gì, tránh nhiễm hồ sơ
            kept_idx = []
        if not kept_idx:
            self._show_profile_status("Đã đổi tên · cụm giọng không nhất quán, chưa nhớ giọng")
            return None
        try:
            spk = db.create_speaker(new_name, color=new_color)
            rec_id = getattr(self, "speaker_profile_recording_id", None) or "unknown"
            payload = [(windows[i][0], rec_id, windows[i][1], windows[i][2]) for i in kept_idx]
            matched = (profile_ctx or {}).get("matched_profile_id")
            source = "correction" if matched not in (None, spk["id"]) else "enroll"
            row_ids = db.add_samples(spk["id"], payload, source=source)
            self._show_profile_status(
                f"Đã đổi tên · đã nhớ giọng \"{spk['name']}\" ({len(row_ids)} mẫu)")
            return {
                "profile_id": spk["id"],
                "speaker_name": spk["name"],
                "row_ids": row_ids,
                "payloads": payload,
                "recording_id": rec_id,
                "db_path": (profile_ctx or {}).get("db_path"),
            }
        except Exception as e:
            print(f"[SpeakerProfile] save samples failed: {e}")
            self._show_profile_status("Đã đổi tên · lỗi khi lưu hồ sơ giọng")
            return None

    def _show_profile_status(self, msg):
        """Trạng thái dạng tooltip nhỏ cạnh con trỏ — không popup, không chặn."""
        try:
            # QToolTip thuộc QtWidgets (import từ QtGui cũ là sai, tooltip
            # không bao giờ hiện)
            from PyQt6.QtWidgets import QToolTip
            from PyQt6.QtGui import QCursor
            QToolTip.showText(QCursor.pos(), msg, self.text_output)
        except Exception:
            pass
        print(f"[SpeakerProfile] {msg}")

    def _maybe_prepare_profile_samples(self):
        """File mở lại / vừa phân đoạn lại mà chưa có cache → trích nền bằng
        QThread (UI không chờ). Trả True nếu đã khởi động worker."""
        _sec, enabled, _auto = self._speaker_profile_settings()
        if not enabled or getattr(self, "_spk_sample_cache", None):
            return False
        if not getattr(self, "has_speaker_diarization", False) or not self.segments:
            return False
        wav = self._playback_cache.get(self.selected_file) if self.selected_file else None
        if not wav or not os.path.exists(wav):
            return False
        try:
            from core.speaker_enroll import compute_recording_id
            self.speaker_profile_recording_id = compute_recording_id(self.selected_file)
            if self.speaker_profile_recording_id:
                remember_recording_file(self.speaker_profile_recording_id,
                                        os.path.abspath(self.selected_file))
        except Exception:
            pass
        self._profile_prepare_thread = SpeakerSamplePrepareThread(wav, self.segments)
        self._profile_prepare_thread.samples_ready.connect(self._on_profile_samples_ready)
        self._profile_prepare_thread.start()
        return True

    def _on_profile_samples_ready(self, samples):
        """Worker chuẩn bị mẫu xong → cập nhật cache + tự điền tên nếu chắc."""
        self._spk_sample_cache = samples or {}
        force = getattr(self, "_pending_force_match", False)
        self._pending_force_match = False
        if not samples:
            if force:
                self._show_profile_status("Không trích được mẫu giọng từ audio này")
            return
        added = self._auto_label_from_samples(samples, force=force)
        if added:
            self._mark_speaker_edit_changed()
            self.render_text_content(immediate=True)
            if force:
                self._show_profile_status(f"Đã nhận diện {added} người từ hồ sơ giọng")
        # dialog rename đang mở cho người nói thiếu mẫu → cập nhật checkbox
        dlg = getattr(self, "_open_rename_dialog", None)
        if dlg is not None and dlg.isVisible() and dlg.profile_context is not None:
            self._refresh_rename_dialog_profile(dlg)

    def _auto_label_from_samples(self, samples, force=False):
        """So khớp mẫu với hồ sơ đã lưu. Trả số tên thêm mới vào transcript.

        Luôn tính matches (để dialog gợi ý khi bấm nhãn); chỉ TỰ ĐIỀN tên khi
        auto_label=True hoặc force=True (nút bấm / xác nhận của người dùng).
        """
        _sec, enabled, auto_label = self._speaker_profile_settings()
        if not enabled or not samples:
            return 0
        try:
            from core.speaker_enroll import (CAMPP_MODEL_PATH, EXTRACT_VERSION,
                                             auto_label_samples)
            from core.speaker_profile import (DEFAULT_MATCH_MARGIN,
                                              DEFAULT_MATCH_THRESHOLD, get_profile_db)
            db = get_profile_db(_sec.get("db_path", "data/speakers.db"))
            db.bind_compatibility(CAMPP_MODEL_PATH, EXTRACT_VERSION)
            try:
                thr = float(_sec.get("match_threshold", DEFAULT_MATCH_THRESHOLD))
                mgn = float(_sec.get("match_margin", DEFAULT_MATCH_MARGIN))
            except (TypeError, ValueError):
                thr, mgn = DEFAULT_MATCH_THRESHOLD, DEFAULT_MATCH_MARGIN
            names, colors, matches = auto_label_samples(samples, db, thr, mgn)
        except Exception as e:
            print(f"[SpeakerProfile] auto-label failed: {e}")
            return 0
        self.speaker_matches = matches
        if not (auto_label or force):
            return 0
        added = 0
        for sid_str, nm in names.items():
            if sid_str not in self.speaker_name_mapping:
                self.speaker_name_mapping[sid_str] = nm
                added += 1
        for sid_str, cl in colors.items():
            self.speaker_colors.setdefault(sid_str, cl)
        return added

    def apply_speaker_profiles(self):
        """Nút '🔗 Nhận diện tên': so khớp người nói hiện tại với hồ sơ đã lưu.

        Chưa có phân tách → hộp thoại lỗi. Đã phân tách → hộp thoại xác nhận
        (kèm tóm tắt số người nói + số hồ sơ) trước khi chạy."""
        if (not getattr(self, "segments", None)
                or not getattr(self, "has_speaker_diarization", False)):
            QMessageBox.warning(
                self.window(), "Nhận diện tên người nói",
                "Chưa có kết quả phân tách người nói để nhận diện tên.\n\n"
                "• Hãy bật 'Phân tách người nói' trong Cấu hình rồi xử lý file\n"
                "• Hoặc bấm 'Phân đoạn lại' nếu file hiện tại xử lý khi chưa bật")
            return

        # Đếm người nói hiện có trong transcript
        speaker_ids = set()
        for seg in self.segments:
            sid = self._get_speaker_id_from_segment(seg)
            if sid not in (None, ""):
                speaker_ids.add(str(sid))
        if not speaker_ids:
            QMessageBox.warning(
                self.window(), "Nhận diện tên người nói",
                "Transcript không có thông tin người nói để nhận diện tên.")
            return

        samples = getattr(self, "_spk_sample_cache", None) or {}
        if not samples:
            # chưa có cache (file cũ / vừa load) → chuẩn bị nền rồi tự nhận diện
            if self._maybe_prepare_profile_samples():
                self._pending_force_match = True
                self._show_profile_status("Đang chuẩn bị mẫu giọng để nhận diện…")
            else:
                QMessageBox.warning(
                    self.window(), "Nhận diện tên người nói",
                    "Chưa có audio/mẫu giọng để so khớp với hồ sơ.\n"
                    "(File gốc cần còn mở được từ vị trí cũ)")
            return

        # Đã đủ điều kiện → bảng xác nhận trước khi chạy
        try:
            _sec, _enabled, _auto = self._speaker_profile_settings()
            from core.speaker_profile import get_profile_db
            db = get_profile_db(_sec.get("db_path", "data/speakers.db"))
            n_profiles = len(db.list_speakers())
        except Exception:
            n_profiles = 0
        ids_short = ", ".join(sorted(speaker_ids, key=lambda x: (len(x), x))[:8])
        confirm = QMessageBox.question(
            self.window(), "Nhận diện tên người nói",
            f"Chạy nhận diện tên theo hồ sơ giọng đã lưu?\n\n"
            f"• Transcript hiện tại: {len(speaker_ids)} người nói "
            f"({ids_short}{'…' if len(speaker_ids) > 8 else ''})\n"
            f"• Hồ sơ giọng đã lưu: {n_profiles} người\n\n"
            f"Người nào khớp chắc với hồ sơ sẽ được điền tên. Tên bạn đã đặt\n"
            f"thủ công trước đó sẽ KHÔNG bị ghi đè.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if confirm != QMessageBox.StandardButton.Yes:
            return

        added = self._auto_label_from_samples(samples, force=True)
        if added:
            self._mark_speaker_edit_changed()
            self.render_text_content(immediate=True)
            self._show_profile_status(f"Đã nhận diện {added} người từ hồ sơ giọng")
        else:
            self._show_profile_status("Không nhận diện thêm được ai từ hồ sơ giọng "
                                      "(hoặc đã được điền trước đó)")

    def open_speaker_profiles(self):
        """Dialog quản lý hồ sơ giọng nói đã lưu."""
        _sec, _enabled, _auto = self._speaker_profile_settings()
        try:
            from core.speaker_profile import get_profile_db
            db = get_profile_db(_sec.get("db_path", "data/speakers.db"))
        except Exception as e:
            QMessageBox.warning(self.window(), "Lỗi", f"Không mở được speakers.db:\n{e}")
            return
        dlg = SpeakerProfilesDialog(db, self.window())
        dlg.exec()

    def _get_speaker_id_from_segment(self, segment):
        """Lấy speaker_id từ segment, ưu tiên trướng speaker_id nếu có"""
        # Ưu tiên dùng speaker_id đã lưu trong segment
        if 'speaker_id' in segment:
            return str(segment['speaker_id'])
        # Nếu không có, trích xuất từ tên
        speaker_name = segment.get('speaker', '')
        match = re.search(r'(\d+)$', str(speaker_name))
        return match.group(1) if match else speaker_name
    
    def _get_speaker_id(self, speaker_name):
        """Trích xuất speaker ID từ tên (e.g., 'Người nói 1' -> '1')"""
        match = re.search(r'(\d+)$', str(speaker_name))
        return match.group(1) if match else speaker_name
    
    def _ensure_segment_split(self, sentence_idx, chunk_idx, direction=None):
        if chunk_idx < 0 or sentence_idx >= len(self.segments):
            return sentence_idx
            
        seg = self.segments[sentence_idx]
        partials = seg.get('partials', [])
        if not partials:
            return sentence_idx
            
        if direction == 'prev':
            split_point = chunk_idx + 1
            if split_point >= len(partials):
                return sentence_idx
        elif direction == 'next':
            split_point = chunk_idx
            if split_point <= 0:
                return sentence_idx
        else:
            split_point = chunk_idx
            if split_point <= 0 or split_point >= len(partials):
                return sentence_idx
            
        left_partials = partials[:split_point]
        right_partials = partials[split_point:]
        
        split_time = right_partials[0].get('timestamp', seg.get('start', 0))
        
        import copy
        left_seg = copy.deepcopy(seg)
        left_seg['partials'] = left_partials
        left_seg['text'] = ' '.join([p.get('text', '').strip() for p in left_partials if p.get('text', '').strip()]).strip()
        left_seg['end'] = split_time
        
        right_seg = copy.deepcopy(seg)
        right_seg['partials'] = right_partials
        right_seg['text'] = ' '.join([p.get('text', '').strip() for p in right_partials if p.get('text', '').strip()]).strip()
        right_seg['start'] = split_time
        if 'start_time' in right_seg:
            right_seg['start_time'] = split_time
            
        self.segments[sentence_idx] = left_seg
        self.segments.insert(sentence_idx + 1, right_seg)
        
        for i in range(sentence_idx, len(self.segments)):
            self.segments[i]['index'] = i
            
        if direction == 'prev':
            return sentence_idx
        return sentence_idx + 1
    def on_split_speaker_requested(self, anchor_id):
        pre_edit_state = self._speaker_edit_snapshot()
        """Xử lý khi yêu cầu tách Người nói"""
        # Convert anchor_id to segment index
        if DEBUG_LOGGING:
            print(f"[TAB_FILE][SPLIT] === SPLIT SPEAKER === anchor_id={anchor_id}")
        if anchor_id >= 1000000:
            adjusted = anchor_id - 1000000
            sentence_idx = adjusted // 1000
            chunk_idx = adjusted % 1000
            sentence_idx = self._ensure_segment_split(sentence_idx, chunk_idx, 'next')
        else:
            sentence_idx = anchor_id
        
        if sentence_idx >= len(self.segments):
            self._restore_speaker_edit_state(pre_edit_state)
            return
        
        # Nếu chưa có diarization, khởi tạo tất cả segment với speaker mặc định
        if not getattr(self, 'has_speaker_diarization', False):
            for seg in self.segments:
                if 'speaker' not in seg:
                    seg['speaker'] = 'Người nói 1'
                    seg['speaker_id'] = 0  # int, consistent with diarization
            self.has_speaker_diarization = True
            self.speaker_name_mapping = {}
            self.block_speaker_names = {}
        
        current_speaker = self.segments[sentence_idx].get('speaker', 'Người nói 1')
        
        # Collect all active speaker names to show in the list
        active_speaker_names = set(self.custom_speaker_names)
        if self.segments:
            for seg in self.segments:
                s_id_str = str(seg.get('speaker_id', 0))
                if s_id_str in self.speaker_name_mapping:
                    active_speaker_names.add(self.speaker_name_mapping[s_id_str])
                else:
                    active_speaker_names.add(seg.get('speaker', 'Người nói 1'))

        dialog = SplitSpeakerDialog(current_speaker, active_speaker_names, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_speaker_name, split_scope = dialog.get_result()
            
            if new_speaker_name:
                self._push_speaker_undo_state(pre_edit_state)
                self.custom_speaker_names.add(new_speaker_name)
                
                if split_scope == "to_end":
                    current_block_end = self._find_block_end(sentence_idx)
                    end_idx = current_block_end if current_block_end > 0 else len(self.segments)
                else:
                    end_idx = sentence_idx + 1
                
                # Tìm speaker_id của speaker đã có theo tên, hoặc tạo mới = max + 1
                target_speaker_id = None
                
                # 1. Tìm trong mapping có tên đã sửa
                for sid_str, mapped_name in self.speaker_name_mapping.items():
                    if mapped_name == new_speaker_name:
                        try:
                            target_speaker_id = int(sid_str)
                        except (ValueError, TypeError):
                            target_speaker_id = sid_str
                        break
                
                # 2. Tìm trong raw segments if not found
                if target_speaker_id is None:
                    for seg in self.segments:
                        if seg.get('speaker') == new_speaker_name:
                            target_speaker_id = seg.get('speaker_id')
                            break
                            
                if target_speaker_id is None:
                    all_ids = [seg.get('speaker_id', 0) for seg in self.segments 
                               if isinstance(seg.get('speaker_id'), int)]
                    target_speaker_id = (max(all_ids) + 1) if all_ids else 0
                
                for i in range(sentence_idx, min(end_idx, len(self.segments))):
                    self.segments[i]['speaker'] = new_speaker_name
                    self.segments[i]['speaker_id'] = target_speaker_id
                
                # Đảm bảo cập nhật checkbox hiển thị speaker labels
                if not self.check_show_speaker_labels.isEnabled():
                    self.check_show_speaker_labels.setEnabled(True)
                    self.check_show_speaker_labels.setChecked(True)
                
                # Reset merged_speaker_blocks để render lại từ đầu
                self.merged_speaker_blocks = []
                
                self._mark_speaker_edit_changed()
                self.render_text_content(immediate=True)
                # Không hiện popup, render trực tiếp
            else:
                self._restore_speaker_edit_state(pre_edit_state)

        else:
            self._restore_speaker_edit_state(pre_edit_state)

    def _find_block_end(self, sentence_idx):
        """Tìm index kết thúc của block chứa sentence_idx"""
        if not self.segments:
            return 0
        
        current_speaker = self.segments[sentence_idx].get('speaker', 'Người nói 1')
        
        # Tìm đến khi gặp speaker khác hoặc hết danh sách
        for i in range(sentence_idx + 1, len(self.segments)):
            if self.segments[i].get('speaker', 'Người nói 1') != current_speaker:
                return i
        
        return len(self.segments)
    
    def _find_block_start(self, sentence_idx):
        """Tìm index bắt đầu của block chứa sentence_idx"""
        if not self.segments:
            return 0
        
        current_speaker = self.segments[sentence_idx].get('speaker', 'Người nói 1')
        
        # Tìm ngược lại đến khi gặp speaker khác hoặc hết danh sách
        for i in range(sentence_idx - 1, -1, -1):
            if self.segments[i].get('speaker', 'Người nói 1') != current_speaker:
                return i + 1
        
        return 0
    
    def on_merge_speaker_requested(self, anchor_id, direction):
        pre_edit_state = self._speaker_edit_snapshot()
        """Xử lý khi yêu cầu gộp Người nói"""
        # Convert anchor_id to segment index
        if anchor_id >= 1000000:
            adjusted = anchor_id - 1000000
            sentence_idx = adjusted // 1000
            chunk_idx = adjusted % 1000
            sentence_idx = self._ensure_segment_split(sentence_idx, chunk_idx, direction)
        else:
            sentence_idx = anchor_id
        
        if sentence_idx >= len(self.segments):
            self._restore_speaker_edit_state(pre_edit_state)
            return
        
        # Nếu chưa có diarization, không cần gộp (chỉ có 1 Người nói mặc định)
        if not getattr(self, 'has_speaker_diarization', False):
            self._restore_speaker_edit_state(pre_edit_state)
            return  # Không hiện popup
        
        current_speaker = self.segments[sentence_idx].get('speaker', 'Người nói 1')
        current_speaker_id = self.segments[sentence_idx].get('speaker_id', 0)
        if DEBUG_LOGGING:
            print(f"[TAB_FILE][MERGE] At sentence_idx={sentence_idx}: current_speaker={current_speaker}, id={current_speaker_id}")
        
        if direction == 'prev':
            if DEBUG_LOGGING:
                print(f"[TAB_FILE][MERGE] Mode: MERGE TO PREVIOUS")
            # Tìm Người nói phía trước
            prev_idx = None
            prev_speaker = None
            for i in range(sentence_idx - 1, -1, -1):
                speaker = self.segments[i].get('speaker', 'Người nói 1')
                if speaker != current_speaker:
                    prev_idx = i
                    prev_speaker = speaker
                    if DEBUG_LOGGING:
                        print(f"[TAB_FILE][MERGE] Found prev speaker at segment[{i}]: '{prev_speaker}'")
                    break
            
            if prev_speaker is None:
                self._restore_speaker_edit_state(pre_edit_state)
                return  # Không hiện popup
            
            # Gộp từ đầu block đến segment hiện tại vào Người nói trước
            block_start = self._find_block_start(sentence_idx)
            # Lấy speaker_id của ngướ i nói trước
            prev_speaker_id = self.segments[prev_idx].get('speaker_id', 0)
            if DEBUG_LOGGING:
                print(f"[TAB_FILE][MERGE] Merging from {block_start} to {sentence_idx} into '{prev_speaker}'")
            self._push_speaker_undo_state(pre_edit_state)
            for i in range(block_start, sentence_idx + 1):
                old_s = self.segments[i].get('speaker', '')
                old_id = self.segments[i].get('speaker_id', '')
                if DEBUG_LOGGING:
                    print(f"[TAB_FILE][MERGE]   segment[{i}]: '{old_s}'(id={old_id}) -> '{prev_speaker}'(id={prev_speaker_id})")
                self.segments[i]['speaker'] = prev_speaker
                self.segments[i]['speaker_id'] = prev_speaker_id
            self.merged_speaker_blocks = []
            self._mark_speaker_edit_changed()
            self.render_text_content(immediate=True)
            
        elif direction == 'next':
            # Tìm Người nói phía sau
            next_idx = None
            next_speaker = None
            for i in range(sentence_idx + 1, len(self.segments)):
                speaker = self.segments[i].get('speaker', 'Người nói 1')
                if speaker != current_speaker:
                    next_idx = i
                    next_speaker = speaker
                    break
            
            if next_speaker is None:
                self._restore_speaker_edit_state(pre_edit_state)
                return  # Không hiện popup
            
            # Gộp từ câu hiện tại đến hết block hiện tại vào Người nói sau
            block_end = self._find_block_end(sentence_idx)
            # Lấy speaker_id của ngướ i nói sau
            next_speaker_id = self.segments[next_idx].get('speaker_id', 0)
            self._push_speaker_undo_state(pre_edit_state)
            for i in range(sentence_idx, block_end):
                self.segments[i]['speaker'] = next_speaker
                self.segments[i]['speaker_id'] = next_speaker_id
            
            # Reset merged_speaker_blocks để render lại từ đầu
            self.merged_speaker_blocks = []
            self._mark_speaker_edit_changed()
            self.render_text_content(immediate=True)
