# common.py - Qt widgets và dialogs dùng chung giữa các tab
# Business logic nằm trong core/

import os
import re
import json
import tempfile
import numpy as np

# === Import business logic từ core/ ===
from core.config import (
    DEBUG_LOGGING,
    BASE_DIR,
    CONFIG_FILE,
    COLORS,
    ALLOWED_THREADS,
    DEFAULT_THREADS,
    MODEL_DOWNLOAD_INFO,
    get_speaker_embedding_models,
    is_diarization_available,
    ensure_bpe_vocab,
    prepare_hotwords_file,
    get_hotwords_config,
)
from core.utils import normalize_vietnamese, fuzzy_score, find_fuzzy_matches
from core.asr_engine import merge_chunks_with_overlap

# Lazy-loaded values
DIARIZATION_AVAILABLE = is_diarization_available()
SPEAKER_EMBEDDING_MODELS = get_speaker_embedding_models()

# === PyQt6 Imports ===
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QFileDialog, QProgressBar, QTextEdit,
                             QComboBox, QSlider, QCheckBox, QGroupBox, QFormLayout, QMessageBox,
                             QFrame, QStyle, QTabWidget, QToolButton, QLineEdit, QDialog,
                             QMenu, QListWidget, QListWidgetItem, QRadioButton, QInputDialog,
                             QCompleter, QSplitter, QStackedWidget)
from PyQt6.QtCore import Qt, QMimeData, pyqtSignal, QUrl, QTime, QTimer, QThread, QPointF
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QTextCursor, QTextBlockFormat, QColor, QTextCharFormat, QPalette
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput, QAudioSource, QMediaDevices, QAudioFormat

# === Import Qt thread wrappers ===
from transcriber import TranscriberThread
from streaming_asr import StreamingASRManager
from streaming_asr_online import OnlineStreamingASRManager

# Re-import SpeakerDiarizer for SpeakerDiarizationThread
try:
    from core.speaker_diarization import SpeakerDiarizer
except ImportError:
    SpeakerDiarizer = None


# =============================================================================
# QT WIDGETS
# =============================================================================

class DragDropLabel(QLabel):
    fileDropped = pyqtSignal(str)
    clicked = pyqtSignal()
    clearRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.has_file = False
        self.setDefaultText()
        self.setStyleSheet(f"""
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
        self.setAcceptDrops(True)

    def setDefaultText(self):
        self.has_file = False
        self.setText(
            "📁 Kéo thả file âm thanh/video hoặc file .asr.json — hoặc bấm để chọn"
            f"<br><span style='font-size:11px;color:{COLORS['text_secondary']};'>"
            "Hỗ trợ: mp3, wav, m4a, mp4, mkv, avi... và file .asr.json (load kết quả đã lưu)"
            "<br>Kết quả chính xác nhất với tập tin ghi âm trực tiếp từ microphone cổ ngỗng."
            "</span>"
        )
        self.setToolTip("")

    def setFileText(self, filename):
        self.has_file = True
        self.setText(f"<b>{filename}</b><br><span style='font-size:11px;color:{COLORS['text_secondary']};'>Bấm để đổi file | Kéo thả file khác</span>")
        self.setToolTip(f"File đã chọn: {filename}\nBấm để chọn file khác")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files:
            self.fileDropped.emit(files[0])

    def mousePressEvent(self, event):
        self.clicked.emit()


class SearchWidget(QWidget):
    searchRequested = pyqtSignal(str)
    nextRequested = pyqtSignal()
    prevRequested = pyqtSignal()
    closed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(24)
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)
        
        self._last_search_text = ""
        self._has_results = False

        self.input = QLineEdit()
        self.input.setPlaceholderText("Tìm...")
        self.input.setFixedWidth(100)
        self.input.setFixedHeight(22)
        self.input.setStyleSheet(f"""
            QLineEdit {{
                border: 1px solid {COLORS['border']};
                border-radius: 3px 0 0 3px;
                padding: 1px 4px;
                font-size: 11px;
                color: {COLORS['text_primary']};
                background-color: {COLORS['bg_input']};
                border-right: none;
                margin: 0px;
            }}
            QLineEdit:focus {{
                border: 1px solid {COLORS['accent']};
                border-right: none;
            }}
        """)
        self.input.returnPressed.connect(self.on_return_pressed)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.timeout.connect(self._do_search)
        self.input.textChanged.connect(self._on_text_changed)

        self.label_count = QLabel("0/0")
        self.label_count.setFixedWidth(28)
        self.label_count.setFixedHeight(22)
        self.label_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_count.setStyleSheet(f"""
            QLabel {{
                color: {COLORS['text_secondary']};
                font-size: 9px;
                background-color: {COLORS['bg_input']};
                padding: 0px;
                margin: 0px;
                border: 1px solid {COLORS['border']};
                border-left: none;
                border-right: none;
            }}
        """)

        self.btn_up = self.create_nav_button("▲", self.prevRequested)
        self.btn_down = self.create_nav_button("▼", self.nextRequested)
        self.btn_close = self.create_nav_button("✕", self.closed, last=True)

        self.layout.addWidget(self.input)
        self.layout.addWidget(self.label_count)
        self.layout.addWidget(self.btn_up)
        self.layout.addWidget(self.btn_down)
        self.layout.addWidget(self.btn_close)
        self.layout.addStretch(0)

    def _on_text_changed(self, text):
        self._search_timer.stop()
        self._search_timer.start(300)

    def _do_search(self):
        text = self.input.text()
        self.searchRequested.emit(text)

    def set_input_width(self, width):
        self.input.setFixedWidth(width)

    def create_nav_button(self, text, signal, last=False):
        btn = QToolButton()
        btn.setText(text)
        btn.setFixedSize(18, 22)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        radius = "0 3px 3px 0" if last else "0"
        border_right = "1px" if last else "none"
        btn.setStyleSheet(f"""
            QToolButton {{
                border: 1px solid {COLORS['border']};
                border-left: none;
                border-right: {border_right} solid {COLORS['border']};
                border-radius: {radius};
                background: {COLORS['bg_input']};
                color: {COLORS['text_secondary']};
                font-size: 9px;
                margin: 0px;
                padding: 0px;
            }}
            QToolButton:hover {{
                color: {COLORS['text_primary']};
                background-color: {COLORS['border']};
            }}
        """)
        btn.clicked.connect(signal.emit)
        return btn

    def on_return_pressed(self):
        text = self.input.text()
        if not text:
            return
        
        # Nếu text giống lần search trước và đã có kết quả, thì nhảy đến kết quả tiếp theo
        if text == self._last_search_text and self._has_results:
            self.nextRequested.emit()
        else:
            # Search mới
            self._last_search_text = text
            self.searchRequested.emit(text)
    
    def set_has_results(self, has_results):
        """Cập nhật trạng thái có kết quả tìm kiếm hay không"""
        self._has_results = has_results

    def clear_search(self):
        self._search_timer.stop()
        self.input.clear()
        self._last_search_text = ""
        self._has_results = False
        self.searchRequested.emit("")


class ClickableTextEdit(QTextEdit):
    sentenceClicked = pyqtSignal(int)
    speakerLabelClicked = pyqtSignal(str, int)
    splitSpeakerRequested = pyqtSignal(int)
    mergeSpeakerRequested = pyqtSignal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMouseTracking(True)
        self.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS['bg_input']};
                color: {COLORS['text_dark']};
                font-size: 14px;
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 8px;
            }}
        """)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.show_context_menu)

    def mouseMoveEvent(self, event):
        anchor = self.anchorAt(event.pos())
        if anchor and (anchor.startswith("spk_") or anchor.startswith("livespk_")):
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.IBeamCursor)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        anchor = self.anchorAt(event.pos())

        if not anchor:
            cursor = self.cursorForPosition(event.pos())
            fmt = cursor.charFormat()
            if fmt.isAnchor():
                anchor = fmt.anchorHref()

        if anchor:
            if anchor.startswith("s_"):
                try:
                    idx = int(anchor.split("_")[1])
                    self.sentenceClicked.emit(idx)
                except Exception:
                    pass
            elif anchor.startswith("spk_"):
                try:
                    parts = anchor.split("_")
                    speaker_id = parts[1]
                    block_index = int(parts[2]) if len(parts) > 2 else 0
                    self.speakerLabelClicked.emit(speaker_id, block_index)
                except Exception:
                    pass
            elif anchor.startswith("livespk_"):
                try:
                    name = anchor.split("livespk_")[1]
                    self.speakerLabelClicked.emit(name, -1)
                except Exception:
                    pass
        super().mousePressEvent(event)

    def show_context_menu(self, position):
        cursor = self.cursorForPosition(position)
        cursor.select(QTextCursor.SelectionType.WordUnderCursor)

        anchor = self.anchorAt(position)
        sent_idx = None

        if anchor and anchor.startswith("s_"):
            try:
                sent_idx = int(anchor.split("_")[1])
            except:
                pass
        else:
            html = self.toHtml()
            block = cursor.block()
            block_text = block.text()
            anchors_in_block = re.findall(r'href=\'s_(\d+)\'', block_text)
            if anchors_in_block:
                sent_idx = int(anchors_in_block[0])

        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                padding: 4px;
            }}
            QMenu::item {{
                padding: 6px 16px;
                border-radius: 2px;
            }}
            QMenu::item:selected {{
                background-color: {COLORS['accent']};
                color: white;
            }}
            QMenu::separator {{
                height: 1px;
                background-color: {COLORS['border']};
                margin: 4px 8px;
            }}
        """)

        if sent_idx is not None:
            split_action = menu.addAction(f"🔀 Tách người nói từ câu này")
            split_action.triggered.connect(lambda: self.splitSpeakerRequested.emit(sent_idx))

            merge_menu = menu.addMenu("⬆️⬇️ Gộp với người nói...")
            merge_prev = merge_menu.addAction("⬆️ Gộp với người nói phía trước")
            merge_prev.triggered.connect(lambda: self.mergeSpeakerRequested.emit(sent_idx, 'prev'))
            merge_next = merge_menu.addAction("⬇️ Gộp với người nói phía sau")
            merge_next.triggered.connect(lambda: self.mergeSpeakerRequested.emit(sent_idx, 'next'))

            menu.addSeparator()

        copy_action = menu.addAction("📋 Sao chép")
        copy_action.triggered.connect(self.copy)

        select_all_action = menu.addAction("📄 Chọn tất cả")
        select_all_action.triggered.connect(self.selectAll)

        menu.exec(self.viewport().mapToGlobal(position))


SPEAKER_COLOR_PALETTE = [
    '#4FC3F7',  # Xanh dương nhạt (mặc định)
    '#81C784',  # Xanh lá
    '#FFB74D',  # Cam
    '#E57373',  # Đỏ nhạt
    '#BA68C8',  # Tím
    '#FFD54F',  # Vàng
    '#4DD0E1',  # Cyan
    '#F06292',  # Hồng
    '#A1887F',  # Nâu nhạt
    '#90A4AE',  # Xám xanh
]

# Biến thể ĐẬM của palette (cùng thứ tự) — dùng làm màu CHỮ khi theme SÁNG.
# Palette gốc là tông pastel Material-300 hợp nền tối; trên nền trắng/xám sáng
# thì vàng #FFD54F, cam #FFB74D... gần như tàng hình (contrast ~1.4:1).
SPEAKER_COLOR_PALETTE_LIGHT = [
    '#0277BD',  # xanh dương
    '#2E7D32',  # xanh lá
    '#E65100',  # cam
    '#C62828',  # đỏ
    '#8E24AA',  # tím
    '#B08800',  # vàng đậm (đọc được trên nền sáng)
    '#00838F',  # cyan
    '#C2185B',  # hồng
    '#6D4C41',  # nâu
    '#455A64',  # xám xanh
]


def speaker_theme_color(hex_color):
    """Màu tên người nói phù hợp theme hiện tại.

    Màu lưu trong speakers.db luôn là màu gốc (palette pastel). Khi render,
    theme sáng map sang biến thể đậm tương ứng để chữ đọc được; màu lạ
    (không nằm trong palette) tự làm đậm dần cho tới khi đủ tối.
    """
    if not hex_color:
        return COLORS['accent']
    from core.config import CURRENT_THEME
    if CURRENT_THEME != 'light':
        return hex_color
    try:
        idx = [c.lower() for c in SPEAKER_COLOR_PALETTE].index(str(hex_color).strip().lower())
        return SPEAKER_COLOR_PALETTE_LIGHT[idx]
    except ValueError:
        pass
    qcol = QColor(hex_color)
    if not qcol.isValid():
        return COLORS['accent']
    while qcol.lightness() > 140:
        qcol = qcol.darker(115)
    return qcol.name()


# === Index recording_id → file gốc (để nghe lại mẫu giọng) ===
# speakers.db chỉ lưu recording_id (hash của path+size), không lưu đường dẫn.
# Mỗi lần tab File tính recording_id cho một file, ghi vào index JSON này;
# dialog Hồ sơ tra ngược để tìm file gốc cho nút Nghe.
RECORDINGS_INDEX_PATH = os.path.join(BASE_DIR, 'data', 'recordings.json')


def remember_recording_file(recording_id, path):
    """Ghi mapping recording_id → đường dẫn file âm thanh gốc."""
    if not recording_id or not path:
        return
    try:
        os.makedirs(os.path.dirname(RECORDINGS_INDEX_PATH), exist_ok=True)
        try:
            with open(RECORDINGS_INDEX_PATH, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
        except (OSError, ValueError):
            mapping = {}
        if mapping.get(recording_id) == path:
            return
        mapping[recording_id] = path
        # Giữ tối đa 200 mục gần nhất (đủ dùng, tránh phình file)
        if len(mapping) > 200:
            for k in list(mapping.keys())[:-200]:
                mapping.pop(k, None)
        with open(RECORDINGS_INDEX_PATH, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


def find_recording_file(recording_id):
    """Tra file gốc theo recording_id. Trả None nếu không có hoặc file đã mất."""
    if not recording_id:
        return None
    try:
        with open(RECORDINGS_INDEX_PATH, 'r', encoding='utf-8') as f:
            path = json.load(f).get(recording_id)
    except (OSError, ValueError):
        return None
    if path and os.path.exists(path):
        return path
    return None


# === QSS checkbox dùng chung ===
# Style ::indicator:checked bằng background-color đơn thuần cho ra Ô VUÔNG ĐẶC
# (đổ đầy màu, không có dấu tích). Muốn hiện dấu ✓ phải gắn image. Tạo ảnh PNG
# một lần trong temp rồi tham chiếu qua image: url(...) — PNG thay vì SVG để
# không phụ thuộc plugin qsvg của Qt.
_check_icon_cache = {}


def _checkbox_icon_path(disabled=False):
    """Tạo (một lần) ảnh dấu ✓ trong suốt cho checkbox, trả về đường dẫn."""
    key = 'disabled' if disabled else 'normal'
    if key in _check_icon_cache:
        return _check_icon_cache[key]
    from PyQt6.QtGui import QPixmap, QPainter, QPen

    if disabled:
        stroke = QColor(255, 255, 255, 170)  # trắng mờ trên nền xám disabled
    else:
        stroke = QColor(255, 255, 255)

    def _draw(size):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Nét dày theo tỉ lệ để dấu ✓ cân với ô 14px lẫn bản @2x
        pen = QPen(stroke, size * 0.16)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        s = size / 14.0
        p.drawPolyline([
            QPointF(3.0 * s, 7.4 * s),
            QPointF(6.0 * s, 10.3 * s),
            QPointF(11.2 * s, 3.9 * s),
        ])
        p.end()
        return pm

    # Tên KHÔNG bắt đầu bằng "asr_" để tránh bị cleanup_temp_files() xóa
    # mỗi lần khởi động app.
    path = os.path.join(tempfile.gettempdir(), f'ui_checkbox_{key}.png')
    try:
        _draw(14).save(path, 'PNG')
        # Bản @2x cho màn HiDPI (Qt tự chọn khi devicePixelRatio = 2)
        _draw(28).save(os.path.join(tempfile.gettempdir(), f'ui_checkbox_{key}@2x.png'), 'PNG')
    except OSError:
        pass
    _check_icon_cache[key] = path.replace('\\', '/')
    return _check_icon_cache[key]


def qss_checkbox(text_color=None, indicator_size=14):
    """QSS QCheckBox dùng chung: ô trống bo góc khi chưa chọn, nền accent +
    dấu ✓ trắng khi đã chọn (không còn ô vuông đặc như style cũ)."""
    icon = _checkbox_icon_path(False)
    icon_disabled = _checkbox_icon_path(True)
    tc = text_color or COLORS['text_secondary']
    return f"""
        QCheckBox {{ color: {tc}; border: none; spacing: 6px; }}
        QCheckBox::indicator {{
            width: {indicator_size}px; height: {indicator_size}px;
            border: 1.5px solid {COLORS['border_light']};
            border-radius: 3px;
            background-color: {COLORS['bg_input']};
        }}
        QCheckBox::indicator:hover {{
            border-color: {COLORS['accent']};
            background-color: {COLORS['bg_elevated']};
        }}
        QCheckBox::indicator:checked {{
            background-color: {COLORS['accent']};
            border-color: {COLORS['accent']};
            image: url('{icon}');
        }}
        QCheckBox::indicator:disabled {{
            background-color: {COLORS['bg_dark']};
            border-color: {COLORS['border']};
        }}
        QCheckBox::indicator:checked:disabled {{
            background-color: {COLORS['border']};
            border-color: {COLORS['border']};
            image: url('{icon_disabled}');
        }}
    """


class SpeakerRenameDialog(QDialog):
    """Dialog để đổi tên người nói"""

    def __init__(self, current_speaker_id, current_name, custom_names, parent=None,
                 current_color=None, profile_context=None):
        super().__init__(parent)
        self.setWindowTitle("Đổi tên người nói")
        # Không còn fixed 400x420 — cho giãn khi xuất hiện dòng gợi ý hồ sơ
        self.setMinimumSize(400, 420)
        self.selected_color = current_color
        # profile_context: dict của tab File (None ở tab Live → dialog như cũ):
        #   {suggestion, has_samples, n_samples, saved_names}
        self.profile_context = profile_context
        self.remember_voice = False
        self.setStyleSheet(f"""
            QDialog {{ background-color: {COLORS['bg_dark']}; }}
            QLabel {{ color: {COLORS['text_primary']}; font-size: 13px; }}
            QLineEdit {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 8px; font-size: 14px; }}
            QLineEdit:focus {{ border: 2px solid {COLORS['accent']}; }}
            QListWidget {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 4px; font-size: 13px; }}
            QListWidget::item {{ padding: 6px; border-radius: 2px; }}
            QListWidget::item:selected {{ background-color: {COLORS['accent']}; color: white; }}
            QListWidget::item:hover {{ background-color: {COLORS['border']}; }}
            QPushButton {{ background-color: {COLORS['accent']}; color: white; border: none; border-radius: 4px; padding: 8px 16px; font-size: 13px; font-weight: bold; }}
            QPushButton:hover {{ background-color: {COLORS['accent_hover']}; }}
            QPushButton:disabled {{ background-color: {COLORS['border']}; color: {COLORS['text_secondary']}; }}
            QPushButton#cancelBtn {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; }}
            QPushButton#cancelBtn:hover {{ background-color: {COLORS['border']}; }}
        """)

        self.current_speaker_id = current_speaker_id
        self.current_name = current_name
        self.custom_names = custom_names
        self.selected_name = None
        self.apply_to_all = False
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        info_label = QLabel(f"<b>Người nói:</b> {self.current_name}")
        layout.addWidget(info_label)

        name_label = QLabel("Tên mới:")
        layout.addWidget(name_label)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Nhập tên mới...")
        layout.addWidget(self.name_input)

        # ── Hồ sơ giọng nói (speakers.db) — chỉ khi tab File truyền context ──
        if self.profile_context:
            suggestion = self.profile_context.get("suggestion")
            if suggestion:
                sug_label = QLabel(
                    f"💡 Gợi ý theo hồ sơ: <b>{suggestion}</b> "
                    f"<span style='color:{COLORS['text_secondary']}'>— bấm để dùng</span>")
                sug_label.setCursor(Qt.CursorShape.PointingHandCursor)
                sug_label.mousePressEvent = lambda ev, s=suggestion: self.name_input.setText(s)
                layout.addWidget(sug_label)

            self.remember_checkbox = QCheckBox()
            # Style riêng: dialog chỉ style QLabel/QLineEdit → checkbox mặc định
            # rendering native (chữ đen trên nền tối ở dark theme, ô check đậm full).
            self.remember_checkbox.setStyleSheet(qss_checkbox(text_color=COLORS['text_primary']))
            self.update_profile_state(self.profile_context)
            layout.addWidget(self.remember_checkbox)

        # Color picker
        color_label = QLabel("Màu tên:")
        layout.addWidget(color_label)
        color_layout = QHBoxLayout()
        color_layout.setSpacing(4)
        self.color_buttons = []
        ring = COLORS['text_primary']  # ring màu trắng bị chìm trên nền sáng
        for color in SPEAKER_COLOR_PALETTE:
            btn = QPushButton()
            btn.setFixedSize(28, 28)
            is_selected = (self.selected_color == color)
            selected_border = f'3px solid {ring}'
            btn.setStyleSheet(f"""
                QPushButton {{ background-color: {color}; border: {selected_border if is_selected else f'2px solid {COLORS["border"]}'}; border-radius: 14px; }}
                QPushButton:hover {{ border: 2px solid {ring}; }}
            """)
            btn.clicked.connect(lambda checked, c=color: self.on_color_selected(c))
            color_layout.addWidget(btn)
            self.color_buttons.append((btn, color))
        color_layout.addStretch()
        layout.addLayout(color_layout)

        if self.custom_names:
            list_label = QLabel("Hoặc chọn từ danh sách đã có:")
            layout.addWidget(list_label)
            self.names_list = QListWidget()
            for name in sorted(self.custom_names):
                self.names_list.addItem(name)
            self.names_list.itemClicked.connect(self.on_name_selected)
            layout.addWidget(self.names_list)
        else:
            self.names_list = None

        layout.addStretch()

        btn_layout = QHBoxLayout()
        self.btn_apply_all = QPushButton("🔄 Sửa tất cả")
        self.btn_apply_all.setMinimumWidth(140)
        self.btn_apply_all.setToolTip("Đổi tên hiển thị cho tất cả đoạn có cùng người nói này")
        self.btn_apply_all.clicked.connect(self.on_apply_all)
        self.btn_apply_all.setEnabled(False)

        self.btn_select_only = QPushButton("✓ Sửa tên này")
        self.btn_select_only.setToolTip("Gán lại đoạn này cho người nói khác")
        self.btn_select_only.clicked.connect(self.on_select_only)
        self.btn_select_only.setEnabled(False)

        btn_cancel = QPushButton("Hủy")
        btn_cancel.setObjectName("cancelBtn")
        btn_cancel.clicked.connect(self.reject)

        btn_layout.addWidget(self.btn_apply_all)
        btn_layout.addWidget(self.btn_select_only)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)

        self.name_input.textChanged.connect(self.on_input_changed)

    def update_profile_state(self, ctx):
        """Cập nhật checkbox "Nhớ giọng" theo trạng thái mẫu từ tab File.

        Nhãn phản ánh ĐÚNG lý do khi chưa nhớ được giọng thay vì chung chung
        "chưa đủ mẫu rõ":
        - ok            → có N cửa sổ mẫu, tick sẵn, enable
        - extracting    → đang trích mẫu nền cho người này (worker CAM++)
        - db_readonly   → speakers.db chỉ đọc, không ghi được
        - no_diarization→ file chưa có phân tách người nói
        - no_audio      → không tìm thấy audio để trích mẫu
        - no_windows    → trích xong nhưng không được cửa sổ nào (lượt quá
          ngắn <2s hoặc toàn bộ chèn lấn nhau)
        """
        if not hasattr(self, "remember_checkbox"):
            return
        has_samples = bool((ctx or {}).get("has_samples"))
        n_samples = int((ctx or {}).get("n_samples") or 0)
        status = (ctx or {}).get("sample_status") or ("ok" if has_samples else "no_windows")
        labels = {
            "extracting": "💾 Nhớ giọng cho lần sau (đang trích mẫu…)",
            "db_readonly": "💾 Nhớ giọng cho lần sau (speakers.db chỉ đọc)",
            "no_diarization": "💾 Nhớ giọng cho lần sau (chưa phân tách người nói)",
            "no_audio": "💾 Nhớ giọng cho lần sau (không có audio để trích mẫu)",
            "no_windows": "💾 Nhớ giọng cho lần sau (lượt nói quá ngắn để trích mẫu)",
        }
        label = (f"💾 Nhớ giọng cho lần sau ({n_samples} mẫu)" if has_samples
                 else labels.get(status, "💾 Nhớ giọng cho lần sau (chưa đủ mẫu rõ)"))
        self.remember_checkbox.setText(label)
        self.remember_checkbox.setChecked(has_samples)
        self.remember_checkbox.setEnabled(has_samples)
        tooltip = ("Lưu đặc trưng giọng của người nói này vào speakers.db\n"
                   "để tự động nhận diện ở các lần dịch file sau")
        if status == "extracting":
            tooltip = ("Đang trích vector CAM++ từ audio của người nói này.\n"
                       "Checkbox sẽ bật lên khi trích xong (~vài giây).")
        elif status == "no_windows":
            tooltip = ("Người này không có lượt nói nào đủ dài (≥2 giây)\n"
                       "hoặc lượt nói bị chèn lấn — không trích được mẫu rõ ràng.")
        elif status == "no_audio":
            tooltip = ("Không tìm thấy audio 16kHz cache của file hiện tại.\n"
                       "Hãy xử lý lại file để trích mẫu giọng.")
        elif status == "db_readonly":
            tooltip = ("speakers.db đang ở chế độ chỉ đọc (không tương thích)\n"
                       "— chỉ xem được, không lưu mẫu mới.")
        elif status == "no_diarization":
            tooltip = ("Bật 'Phân tách người nói' rồi xử lý lại file\n"
                       "để có dữ liệu giọng nói của từng người.")
        self.remember_checkbox.setToolTip(tooltip)

    def _update_buttons(self):
        has_change = bool(self.name_input.text().strip()) or self.selected_color is not None
        self.btn_apply_all.setEnabled(has_change)
        self.btn_select_only.setEnabled(has_change)

    def on_input_changed(self, text):
        self._update_buttons()

    def on_color_selected(self, color):
        self.selected_color = color
        self._update_buttons()
        ring = COLORS['text_primary']
        for btn, c in self.color_buttons:
            is_selected = (c == color)
            selected_border = f'3px solid {ring}'
            btn.setStyleSheet(f"""
                QPushButton {{ background-color: {c}; border: {selected_border if is_selected else f'2px solid {COLORS["border"]}'}; border-radius: 14px; }}
                QPushButton:hover {{ border: 2px solid {ring}; }}
            """)

    def on_name_selected(self, item):
        self.name_input.setText(item.text())

    def on_apply_all(self):
        self.selected_name = self.name_input.text().strip()
        self.apply_to_all = True
        if self.profile_context is not None:
            self.remember_voice = self.remember_checkbox.isChecked()
        self.accept()

    def on_select_only(self):
        self.selected_name = self.name_input.text().strip()
        self.apply_to_all = False
        self.accept()

    def get_result(self):
        return self.selected_name, self.apply_to_all, self.selected_color

    def get_result_ext(self):
        """Bản 4-giá trị khi có profile_context: (name, apply_all, color, remember_voice)."""
        return self.selected_name, self.apply_to_all, self.selected_color, self.remember_voice


class SpeakerProfilesDialog(QDialog):
    """Quản lý hồ sơ giọng nói đã lưu (speakers.db): đổi tên, xóa, xem/xóa mẫu, xuất DB."""

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self.setWindowTitle("👤 Hồ sơ giọng nói")
        self.setMinimumSize(600, 520)
        self.resize(720, 560)
        self.db = db
        self.current_speaker_id = None
        self.setStyleSheet(f"""
            QDialog {{ background-color: {COLORS['bg_dark']}; }}
            QLabel {{ color: {COLORS['text_primary']}; font-size: 13px; background: transparent; }}
            QLabel#dialogTitle {{ font-size: 15px; font-weight: bold; }}
            QLabel#dialogSubtitle {{ font-size: 12px; color: {COLORS['text_secondary']}; }}
            QLabel#paneLabel {{ font-size: 12px; font-weight: bold; color: {COLORS['text_secondary']}; }}
            QLabel#emptyHint {{ font-size: 12px; font-style: italic; color: {COLORS['text_secondary']}; }}
            QListWidget {{
                background-color: {COLORS['bg_card']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 6px;
                padding: 4px;
                font-size: 13px;
                outline: 0;
            }}
            QListWidget::item {{ padding: 7px 9px; border-radius: 4px; margin: 1px 2px; }}
            /* :hover PHẢI khai báo color tường minh — không có thì Qt render
               chữ trắng/mặc định trên nền hover sáng → chữ chìm mất */
            QListWidget::item:hover {{ background-color: {COLORS['bg_elevated']}; color: {COLORS['text_primary']}; }}
            QListWidget::item:selected {{ background-color: {COLORS['accent']}; color: white; }}
            QListWidget::item:selected:hover {{ background-color: {COLORS['accent_hover']}; color: white; }}
            /* Handle splitter cũ render thành cột ĐEN to — vẽ thành vạch mảnh
               ở giữa với vùng hover rộng để dễ kéo đổi tỉ lệ */
            QSplitter::handle:horizontal {{
                width: 6px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(0,0,0,0), stop:0.46 {COLORS['border']}, stop:0.54 {COLORS['border']}, stop:1 rgba(0,0,0,0));
            }}
            QSplitter::handle:horizontal:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(0,0,0,0), stop:0.42 {COLORS['accent']}, stop:0.58 {COLORS['accent']}, stop:1 rgba(0,0,0,0));
            }}
            QPushButton {{ background-color: {COLORS['accent']}; color: white; border: none; border-radius: 4px; padding: 8px 16px; font-size: 13px; font-weight: bold; }}
            QPushButton:hover {{ background-color: {COLORS['accent_hover']}; }}
            QPushButton:disabled {{ background-color: {COLORS['border']}; color: {COLORS['text_secondary']}; }}
            QPushButton#cancelBtn {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; }}
            QPushButton#cancelBtn:hover {{ background-color: {COLORS['border']}; }}
            QPushButton#secondaryBtn {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; }}
            QPushButton#secondaryBtn:hover {{ background-color: {COLORS['border']}; }}
        """)
        self.init_ui()
        self.refresh()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(18, 16, 18, 16)

        # ── Header: tiêu đề + mô tả ngắn, kẻ ngang phân tách ──
        title = QLabel("👤 Hồ sơ giọng nói")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        subtitle = QLabel("Người nói đã nhớ giọng (speakers.db) — tự nhận diện ở các lần dịch file sau")
        subtitle.setObjectName("dialogSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        header_sep = QFrame()
        header_sep.setFixedHeight(1)
        header_sep.setStyleSheet(f"background-color: {COLORS['border']}; border: none;")
        layout.addWidget(header_sep)

        self.warn_label = QLabel("")
        self.warn_label.setWordWrap(True)
        # Cam pastel hardcode cũ (#FFB74D) gần như chìm trên nền sáng → dùng
        # warning_text theo theme (đủ tương phản cả light lẫn dark)
        self.warn_label.setStyleSheet(f"color: {COLORS['warning_text']}; font-size: 12px;")
        self.warn_label.hide()
        layout.addWidget(self.warn_label)

        # Hai view TRÁI-PHẢI: trái = danh sách người nói, phải = mẫu giọng của
        # người đang chọn (QSplitter cho phép kéo đổi tỉ lệ hai bên)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        # ── Trái: người nói ──
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        speakers_label = QLabel("NGƯỜI NÓI")
        speakers_label.setObjectName("paneLabel")
        left_layout.addWidget(speakers_label)
        self.speakers_list = QListWidget()
        self.speakers_list.itemSelectionChanged.connect(self.on_speaker_selected)
        self.speakers_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.speakers_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_layout.addWidget(self.speakers_list, stretch=1)

        btn_row1 = QHBoxLayout()
        self.btn_rename = QPushButton("📝 Đổi tên")
        self.btn_rename.setObjectName("secondaryBtn")
        self.btn_rename.setToolTip("Đổi tên hiển thị cho người nói này")
        self.btn_rename.clicked.connect(self.rename_selected)
        self.btn_delete = QPushButton("🗑 Xóa hồ sơ")
        self.btn_delete.setObjectName("secondaryBtn")
        self.btn_delete.setToolTip("Xóa hồ sơ cùng toàn bộ mẫu giọng đã lưu")
        self.btn_delete.clicked.connect(self.delete_selected)
        btn_row1.addWidget(self.btn_rename)
        btn_row1.addWidget(self.btn_delete)
        left_layout.addLayout(btn_row1)
        splitter.addWidget(left_pane)

        # ── Phải: mẫu giọng của người đang chọn ──
        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.samples_label = QLabel("MẪU GIỌNG")
        self.samples_label.setObjectName("paneLabel")
        right_layout.addWidget(self.samples_label)

        # Stack 2 trang: placeholder khi trống / danh sách mẫu khi có chọn
        self.samples_stack = QStackedWidget()
        empty_page = QWidget()
        empty_layout = QVBoxLayout(empty_page)
        empty_layout.addStretch()
        self.samples_empty_hint = QLabel("← Chọn một người nói để xem mẫu giọng")
        self.samples_empty_hint.setObjectName("emptyHint")
        self.samples_empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.samples_empty_hint.setWordWrap(True)
        empty_layout.addWidget(self.samples_empty_hint)
        empty_layout.addStretch()
        self.samples_stack.addWidget(empty_page)      # index 0 — trống
        self.samples_list = QListWidget()
        self.samples_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.samples_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.samples_list.itemDoubleClicked.connect(self._on_sample_double_clicked)
        self.samples_stack.addWidget(self.samples_list)  # index 1 — có mẫu
        right_layout.addWidget(self.samples_stack, stretch=1)

        btn_row2 = QHBoxLayout()
        self.btn_play_sample = QPushButton("▶ Nghe mẫu")
        self.btn_play_sample.setObjectName("secondaryBtn")
        self.btn_play_sample.setToolTip(
            "Nghe lại đúng đoạn audio của mẫu giọng này.\n"
            "Cần file gốc còn nằm ở đường dẫn đã xử lý trên máy.")
        self.btn_play_sample.setEnabled(False)
        self.btn_play_sample.clicked.connect(self._on_play_clicked)
        btn_row2.addWidget(self.btn_play_sample)
        self.btn_del_sample = QPushButton("❌ Xóa mẫu đã chọn")
        self.btn_del_sample.setObjectName("secondaryBtn")
        self.btn_del_sample.clicked.connect(self.delete_selected_sample)
        self.btn_del_sample.setEnabled(False)
        btn_row2.addWidget(self.btn_del_sample)
        btn_row2.addStretch()
        right_layout.addLayout(btn_row2)
        splitter.addWidget(right_pane)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([260, 380])
        layout.addWidget(splitter, stretch=1)

        btn_row3 = QHBoxLayout()
        btn_export = QPushButton("📤 Xuất speakers.db…")
        btn_export.setToolTip("Tạo bản sao speakers.db bằng SQLite backup API — "
                              "chép được sang thư mục/máy khác ngay cả khi app đang mở")
        btn_export.clicked.connect(self.export_db)
        btn_close = QPushButton("Đóng")
        btn_close.setObjectName("cancelBtn")
        btn_close.clicked.connect(self.reject)
        btn_row3.addWidget(btn_export)
        btn_row3.addStretch()
        btn_row3.addWidget(btn_close)
        layout.addLayout(btn_row3)

        # ── Player nghe lại mẫu giọng (ngắn t_start → t_end) ──
        self._player = QMediaPlayer()
        self._audio_out = QAudioOutput()
        self._player.setAudioOutput(self._audio_out)
        self._player.mediaStatusChanged.connect(self._on_media_status)
        self._player.errorOccurred.connect(self._on_player_error)
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._stop_playback)
        self._pending_seek_ms = None
        self._pending_play_ms = 0
        self._playing_row = -1

    # ── Nghe lại mẫu giọng ──

    def _on_play_clicked(self):
        row = self.samples_list.currentRow()
        if row < 0:
            return
        if row == self._playing_row:
            self._stop_playback()
            return
        self._play_row(row)

    def _on_sample_double_clicked(self, item):
        row = self.samples_list.row(item)
        if row < 0:
            return
        if row == self._playing_row:
            self._stop_playback()
            return
        self._play_row(row)

    def _play_row(self, row):
        item = self.samples_list.item(row)
        if item is None:
            return
        recording_id = item.data(Qt.ItemDataRole.UserRole + 1)
        t_start = float(item.data(Qt.ItemDataRole.UserRole + 2) or 0.0)
        t_end = float(item.data(Qt.ItemDataRole.UserRole + 3) or 0.0)
        path = find_recording_file(recording_id)
        if not path:
            from PyQt6.QtWidgets import QToolTip
            from PyQt6.QtGui import QCursor
            QToolTip.showText(
                QCursor.pos(),
                "Không tìm thấy file âm thanh gốc của mẫu này trên máy\n"
                "(file đã bị xóa/di chuyển, hoặc mẫu từ máy khác).",
                self.samples_list)
            return
        dur_ms = max(300, int((t_end - t_start) * 1000))
        self._stop_timer.stop()
        self._set_playing_row(row)
        url = QUrl.fromLocalFile(path)
        if self._player.source() != url:
            # setSource mới → hẹn LoadedMedia rồi seek tới t_start và play
            self._pending_seek_ms = int(t_start * 1000)
            self._pending_play_ms = dur_ms
            self._player.stop()
            self._player.setSource(url)
        else:
            self._player.setPosition(int(t_start * 1000))
            self._player.play()
            self._stop_timer.start(dur_ms + 300)

    def _stop_playback(self):
        self._stop_timer.stop()
        self._pending_seek_ms = None
        self._player.stop()
        self._set_playing_row(-1)

    def _set_playing_row(self, row):
        if 0 <= self._playing_row < self.samples_list.count():
            old = self.samples_list.item(self._playing_row)
            if old is not None and old.text().startswith("▶ "):
                old.setText(old.text()[2:])
        self._playing_row = row
        if row >= 0:
            item = self.samples_list.item(row)
            if item is not None and not item.text().startswith("▶ "):
                item.setText("▶ " + item.text())
        self.btn_play_sample.setText("⏹ Dừng" if row >= 0 else "▶ Nghe mẫu")

    def _on_media_status(self, status):
        if (status == QMediaPlayer.MediaStatus.LoadedMedia
                and self._pending_seek_ms is not None):
            self._player.setPosition(self._pending_seek_ms)
            self._player.play()
            self._stop_timer.start(self._pending_play_ms + 300)
            self._pending_seek_ms = None

    def _on_player_error(self, error, error_string):
        from PyQt6.QtWidgets import QToolTip
        from PyQt6.QtGui import QCursor
        QToolTip.showText(QCursor.pos(),
                          f"Không phát được audio: {error_string or error}",
                          self.samples_list)
        self._set_playing_row(-1)

    def reject(self):
        # Đóng dialog → dừng audio đang phát
        self._stop_playback()
        super().reject()

    def _update_samples_view(self):
        """Hiện placeholder khi danh sách mẫu trống, thay vì ô trắng trơn."""
        empty = self.samples_list.count() == 0
        self.samples_stack.setCurrentIndex(0 if empty else 1)
        if empty:
            if self.current_speaker_id is None:
                self.samples_empty_hint.setText("← Chọn một người nói để xem mẫu giọng")
            else:
                self.samples_empty_hint.setText("Người này chưa có mẫu giọng nào")

    def refresh(self):
        if not self.db.writable:
            self.warn_label.setText(f"⚠ DB ở chế độ chỉ đọc: {self.db.incompatible_reason}. "
                                    f"Vẫn xem/xuất được; không nhận diện hay thêm mẫu mới.")
            self.warn_label.show()
        self.speakers_list.clear()
        for spk in self.db.list_speakers():
            item_text = f"{spk['name']}  —  {spk['n']} mẫu"
            if spk.get("color"):
                item_text = f"●  {item_text}"
            item = QListWidgetItem(item_text)
            if spk.get("color"):
                from PyQt6.QtGui import QColor as _QColor
                item.setForeground(_QColor(speaker_theme_color(spk["color"])))
            item.setData(Qt.ItemDataRole.UserRole, spk["id"])
            self.speakers_list.addItem(item)
        self.current_speaker_id = None
        self.samples_list.clear()
        self.samples_label.setText("MẪU GIỌNG")
        self._update_samples_view()
        self._update_buttons()

    def _selected_speaker_id(self):
        item = self.speakers_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def on_speaker_selected(self):
        self.current_speaker_id = self._selected_speaker_id()
        self.samples_list.clear()
        self._stop_playback()  # đổi người nói → dừng audio đang nghe
        if self.current_speaker_id is None:
            self.samples_label.setText("MẪU GIỌNG")
            self._update_samples_view()
            self._update_buttons()
            return
        samples = self.db.list_samples(self.current_speaker_id)
        name = self.speakers_list.currentItem().text().split("—")[0].strip("● ")
        self.samples_label.setText(f"MẪU GIỌNG — {name} ({len(samples)})")
        for s in samples:
            dur = (s["t_end"] or 0) - (s["t_start"] or 0)
            txt = (f"#{s['id']} · bản ghi {s['recording_id'] or '?'} · "
                   f"{s['t_start']:.1f}s → {s['t_end']:.1f}s ({dur:.1f}s) · {s['source']}")
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, s["id"])
            # Roles phụ cho nút Nghe: recording_id + khoảng thời gian mẫu
            item.setData(Qt.ItemDataRole.UserRole + 1, s.get("recording_id"))
            item.setData(Qt.ItemDataRole.UserRole + 2, s.get("t_start") or 0.0)
            item.setData(Qt.ItemDataRole.UserRole + 3, s.get("t_end") or 0.0)
            item.setToolTip(txt + "\n\nNhấn đúp để nghe đoạn này")
            self.samples_list.addItem(item)
        self._update_samples_view()
        self._update_buttons()

    def _update_buttons(self):
        has_spk = self.current_speaker_id is not None
        self.btn_rename.setEnabled(has_spk)
        self.btn_delete.setEnabled(has_spk)
        has_sample = self.samples_list.currentRow() >= 0
        self.btn_del_sample.setEnabled(has_sample)
        self.btn_play_sample.setEnabled(has_sample)

    def rename_selected(self):
        spk_id = self._selected_speaker_id()
        if spk_id is None:
            return
        current = next((s["name"] for s in self.db.list_speakers() if s["id"] == spk_id), "")
        new_name, ok = QInputDialog.getText(self, "Đổi tên hồ sơ", "Tên mới:", text=current)
        if ok and new_name.strip():
            try:
                self.db.update_speaker(spk_id, name=new_name.strip())
                self.refresh()
            except Exception as e:
                QMessageBox.warning(self, "Lỗi", f"Không đổi được tên:\n{e}")

    def delete_selected(self):
        spk_id = self._selected_speaker_id()
        if spk_id is None:
            return
        name = next((s["name"] for s in self.db.list_speakers() if s["id"] == spk_id), "?")
        reply = QMessageBox.question(
            self, "Xóa hồ sơ",
            f"Xóa hồ sơ \"{name}\" cùng toàn bộ mẫu giọng?\n"
            f"Người này sẽ không còn được tự nhận diện ở các lần dịch sau.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.db.delete_speaker(spk_id)
            self.refresh()

    def delete_selected_sample(self):
        item = self.samples_list.currentItem()
        if item is None or self.current_speaker_id is None:
            return
        self.db.remove_sample_ids([item.data(Qt.ItemDataRole.UserRole)])
        self.on_speaker_selected()

    def export_db(self):
        default_name = os.path.join(BASE_DIR, "speakers_backup.db")
        path, _ = QFileDialog.getSaveFileName(self, "Xuất speakers.db",
                                              default_name, "SQLite DB (*.db)")
        if not path:
            return
        try:
            self.db.export_to(path)
            QMessageBox.information(self, "Đã xuất",
                                    f"Đã xuất bản sao speakers.db ra:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "Lỗi", f"Không xuất được DB:\n{e}")


class SpeakerHotkeyDialog(QDialog):
    """Dialog để cấu hình Hotkey người nói"""
    def __init__(self, hotkey_config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cấu hình Hotkey Người nói")
        self.setFixedSize(450, 500)
        self.setStyleSheet(f"""
            QDialog {{ background-color: {COLORS['bg_dark']}; }}
            QLabel {{ color: {COLORS['text_primary']}; font-size: 13px; }}
            QLineEdit {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 6px; font-size: 13px; }}
            QLineEdit:focus {{ border: 2px solid {COLORS['accent']}; }}
            QPushButton {{ background-color: {COLORS['accent']}; color: white; border: none; border-radius: 4px; padding: 8px 16px; font-size: 13px; font-weight: bold; }}
            QPushButton:hover {{ background-color: {COLORS['accent_hover']}; }}
            QScrollArea {{ border: none; background: transparent; }}
        """)

        self.hotkey_config = hotkey_config.copy() if hotkey_config else {}
        for i in range(1, 10):
            if str(i) not in self.hotkey_config:
                self.hotkey_config[str(i)] = ""
        self.inputs = {}
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(20, 20, 20, 20)

        title = QLabel("<h2>Cấu hình Phím tắt Người nói</h2>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel("<b>STT</b>"))
        header_layout.addWidget(QLabel("<b>Phím</b>"))
        header_layout.addWidget(QLabel("<b>Tên người nói (Để trống = Ẩn)</b>"))
        layout.addLayout(header_layout)

        from PyQt6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_widget.setStyleSheet("background: transparent;")
        content_layout = QVBoxLayout(content_widget)
        content_layout.setSpacing(8)

        for i in range(1, 10):
            row_layout = QHBoxLayout()
            lbl_stt = QLabel(str(i))
            lbl_stt.setFixedWidth(30)
            lbl_stt.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_key = QLabel(f"Num {i}")
            lbl_key.setFixedWidth(50)
            lbl_key.setStyleSheet(f"color: {COLORS['accent']}; font-weight: bold;")
            lbl_key.setAlignment(Qt.AlignmentFlag.AlignCenter)
            inp = QLineEdit()
            inp.setPlaceholderText(f"Nhập tên cho phím {i}...")
            inp.setText(self.hotkey_config.get(str(i), ""))
            self.inputs[str(i)] = inp
            row_layout.addWidget(lbl_stt)
            row_layout.addWidget(lbl_key)
            row_layout.addWidget(inp)
            content_layout.addLayout(row_layout)

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)

        info = QLabel("<i>Lưu ý: Trong khi dịch trực tiếp, bấm phím số tương ứng để chèn tên người nói.</i>")
        info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        info.setWordWrap(True)
        layout.addWidget(info)

        btn_layout = QHBoxLayout()
        btn_save = QPushButton("Lưu cấu hình")
        btn_save.clicked.connect(self.save_config)
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setStyleSheet(f"background-color: {COLORS['bg_card']}; border: 1px solid {COLORS['border']}; color: {COLORS['text_primary']};")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_save)
        layout.addLayout(btn_layout)

    def save_config(self):
        for i in range(1, 10):
            self.hotkey_config[str(i)] = self.inputs[str(i)].text().strip()
        self.accept()

    def get_config(self):
        return self.hotkey_config


class SplitSpeakerDialog(QDialog):
    """Dialog để tách người nói với QCompleter fuzzy filter"""

    def __init__(self, current_speaker, custom_names, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tách người nói")
        self.setFixedSize(380, 280)
        self.setStyleSheet(f"""
            QDialog {{ background-color: {COLORS['bg_dark']}; }}
            QLabel {{ color: {COLORS['text_primary']}; font-size: 13px; }}
            QLineEdit {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 8px; font-size: 14px; }}
            QLineEdit:focus {{ border: 2px solid {COLORS['accent']}; }}
            QComboBox {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; border-radius: 4px; padding: 8px 10px; font-size: 14px; min-height: 24px; }}
            QComboBox:focus {{ border: 2px solid {COLORS['accent']}; }}
            QComboBox::drop-down {{ border-left: 2px solid {COLORS['border']}; width: 32px; background-color: {COLORS['bg_dark']}; }}
            QComboBox::down-arrow {{ image: url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNCIgaGVpZ2h0PSIxNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjMiPjxwYXRoIGQ9Ik02IDlsNiA2IDYtNiIvPjwvc3ZnPg==); width: 14px; height: 14px; }}
            QComboBox QAbstractItemView {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; selection-background-color: {COLORS['accent']}; border: 1px solid {COLORS['border']}; padding: 4px; }}
            QRadioButton {{ color: {COLORS['text_primary']}; font-size: 13px; spacing: 8px; }}
            QRadioButton::indicator {{ width: 18px; height: 18px; border: 2px solid {COLORS['border']}; border-radius: 9px; background-color: {COLORS['bg_card']}; }}
            QRadioButton::indicator:checked {{ border: 2px solid {COLORS['accent']}; background-color: {COLORS['accent']}; }}
            QPushButton {{ background-color: {COLORS['accent']}; color: white; border: none; border-radius: 4px; padding: 8px 16px; font-size: 13px; font-weight: bold; }}
            QPushButton:hover {{ background-color: {COLORS['accent_hover']}; }}
            QPushButton#cancelBtn {{ background-color: {COLORS['bg_card']}; color: {COLORS['text_primary']}; border: 1px solid {COLORS['border']}; }}
            QPushButton#cancelBtn:hover {{ background-color: {COLORS['border']}; }}
        """)

        self.current_speaker = current_speaker
        self.all_names = sorted(set(custom_names))
        self.filtered_names = [n for n in self.all_names if n != current_speaker]
        self.new_speaker_name = None
        self.split_scope = "to_end"
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        info_label = QLabel(f"<b>Người nói hiện tại:</b> {self.current_speaker}")
        layout.addWidget(info_label)
        layout.addSpacing(8)
        new_speaker_label = QLabel("Chọn người nói mới:")
        layout.addWidget(new_speaker_label)

        self.speaker_combo = QComboBox()
        self.speaker_combo.setEditable(True)
        self.speaker_combo.setPlaceholderText("Nhập hoặc chọn người nói...")
        self.speaker_combo.setMinimumHeight(32)
        
        # Thêm tất cả tên vào combo
        for name in self.filtered_names:
            self.speaker_combo.addItem(name)
        
        # Tạo QCompleter cho fuzzy filter
        self.completer = QCompleter(self.filtered_names, self)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        
        # Kết nối completer với line edit
        self.speaker_combo.lineEdit().setCompleter(self.completer)
        
        # Khi text thay đổi, cập nhật completer model với fuzzy search
        self.speaker_combo.lineEdit().textEdited.connect(self.on_text_edited)
        
        layout.addWidget(self.speaker_combo)

        layout.addSpacing(12)
        scope_label = QLabel("Phạm vi tách:")
        layout.addWidget(scope_label)

        self.radio_to_end = QRadioButton("Từ câu này đến hết đoạn")
        self.radio_to_end.setChecked(True)
        self.radio_only_this = QRadioButton("Chỉ câu này")
        layout.addWidget(self.radio_to_end)
        layout.addWidget(self.radio_only_this)
        layout.addStretch()

        btn_layout = QHBoxLayout()
        btn_ok = QPushButton("✓ Xác nhận")
        btn_ok.clicked.connect(self.on_confirm)
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setObjectName("cancelBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)

    def on_text_edited(self, text):
        """Cập nhật completer model với fuzzy filter"""
        text = text.strip().lower()
        
        if not text:
            # Hiện tất cả
            model = self.completer.model()
            model.setStringList(self.filtered_names)
            return
        
        # Filter với fuzzy search
        matches = []
        text_norm = normalize_vietnamese(text)
        
        for name in self.filtered_names:
            name_lower = name.lower()
            name_norm = normalize_vietnamese(name)
            
            score = 0
            # Exact substring match
            if text in name_lower:
                score = 100
            # Normalized match (không dấu)
            elif text_norm in name_norm:
                score = 80
            # Fuzzy match
            else:
                from difflib import SequenceMatcher
                ratio = SequenceMatcher(None, text_norm, name_norm).ratio()
                if ratio > 0.3:
                    score = ratio * 50
            
            if score > 0:
                matches.append((name, score))
        
        # Sắp xếp và giới hạn 20 kết quả
        matches.sort(key=lambda x: x[1], reverse=True)
        filtered = [m[0] for m in matches[:20]]
        
        # Cập nhật completer model
        model = self.completer.model()
        model.setStringList(filtered)
        
        # Hiện popup nếu có kết quả
        if len(filtered) > 0:
            self.completer.complete()

    def on_confirm(self):
        self.new_speaker_name = self.speaker_combo.currentText().strip()
        if not self.new_speaker_name:
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập tên người nói mới!")
            return
        self.split_scope = "to_end" if self.radio_to_end.isChecked() else "only_this"
        self.accept()

    def get_result(self):
        return self.new_speaker_name, self.split_scope


class SpeakerDiarizationThread(QThread):
    """Worker thread for running speaker diarization only (without transcription)"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(list, float, list)
    error = pyqtSignal(str)

    def __init__(self, audio_file, segments, speaker_model_id, num_speakers, num_threads, **kwargs):
        super().__init__()
        self.audio_file = audio_file
        self.segments = segments
        self.speaker_model_id = speaker_model_id
        self.num_speakers = num_speakers
        self.num_threads = num_threads
        self.threshold = kwargs.get('threshold', 0.6)
        self.is_running = True

    def stop(self):
        self.is_running = False

    def run(self):
        try:
            from core.speaker_diarization import run_diarization

            speaker_segments_raw, elapsed, results = run_diarization(
                audio_file=self.audio_file,
                segments=self.segments,
                speaker_model_id=self.speaker_model_id,
                num_speakers=self.num_speakers,
                num_threads=self.num_threads,
                threshold=self.threshold,
                progress_callback=self.progress.emit,
                cancel_check=lambda: not self.is_running
            )

            self.finished.emit(speaker_segments_raw, elapsed, results)

        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            self.error.emit(error_msg)


class MicrophoneRecordThread(QThread):
    """Thread for recording audio from microphone"""
    volume_changed = pyqtSignal(float)
    chunk_ready = pyqtSignal(bytes)
    error = pyqtSignal(str)

    def __init__(self, device_index=None, sample_rate=16000):
        super().__init__()
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.is_recording = False
        self.audio_source = None
        self.io_device = None

    def stop(self):
        self.is_recording = False
        if self.io_device:
            self.io_device.close()

    def _resample_audio(self, audio_data, src_rate, dst_rate):
        if src_rate == dst_rate:
            return audio_data
        ratio = dst_rate / src_rate
        new_length = int(len(audio_data) * ratio)
        try:
            from scipy import signal
            resampled = signal.resample(audio_data, new_length)
            return resampled.astype(np.int16)
        except ImportError:
            old_indices = np.arange(len(audio_data))
            new_indices = np.linspace(0, len(audio_data) - 1, new_length)
            resampled = np.interp(new_indices, old_indices, audio_data)
            return resampled.astype(np.int16)

    def run(self):
        try:
            self.is_recording = True
            devices = QMediaDevices.audioInputs()
            if not devices:
                self.error.emit("Không tìm thấy microphone")
                return

            device = devices[self.device_index] if self.device_index is not None and self.device_index < len(devices) else devices[0]

            format = QAudioFormat()
            format.setSampleRate(self.sample_rate)
            format.setChannelCount(1)
            format.setSampleFormat(QAudioFormat.SampleFormat.Int16)

            actual_channels = 1
            actual_sample_rate = self.sample_rate
            if not device.isFormatSupported(format):
                format = device.preferredFormat()
                actual_channels = format.channelCount()
                actual_sample_rate = format.sampleRate()

            self.audio_source = QAudioSource(device, format)
            self.io_device = self.audio_source.start()

            while self.is_recording:
                if self.io_device and self.io_device.bytesAvailable() > 0:
                    data = self.io_device.readAll()
                    data_bytes = bytes(data)
                    if len(data_bytes) == 0:
                        continue

                    audio_data = np.frombuffer(data_bytes, dtype=np.int16)
                    if actual_channels == 2:
                        audio_data = audio_data.reshape(-1, 2).mean(axis=1).astype(np.int16)
                    if actual_sample_rate != self.sample_rate:
                        audio_data = self._resample_audio(audio_data, actual_sample_rate, self.sample_rate)

                    if not hasattr(self, '_audio_accumulator'):
                        self._audio_accumulator = np.array([], dtype=np.int16)
                    self._audio_accumulator = np.concatenate([self._audio_accumulator, audio_data])

                    samples_per_chunk = int(self.sample_rate * 0.05)
                    while len(self._audio_accumulator) >= samples_per_chunk:
                        chunk = self._audio_accumulator[:samples_per_chunk]
                        self._audio_accumulator = self._audio_accumulator[samples_per_chunk:]
                        self.chunk_ready.emit(chunk.tobytes())
                        volume = np.abs(chunk).mean() / 32768.0
                        self.volume_changed.emit(min(volume * 3, 1.0))

                QThread.msleep(20)

        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n{traceback.format_exc()}")


# =============================================================================
# UTILITY FUNCTIONS (Qt-dependent)
# =============================================================================

def show_missing_model_dialog(parent, model_name: str, model_path: str):
    """Hiển thị thông báo thiếu model với hướng dẫn tải về."""
    if model_name not in MODEL_DOWNLOAD_INFO:
        QMessageBox.critical(parent, "Lỗi - Không tìm thấy Model",
            f"Không tìm thấy model: {model_name}\n\nThư mục mong đợi: {model_path}\n\nVui lòng tải model và giải nén vào thư mục models/")
        return

    info = MODEL_DOWNLOAD_INFO[model_name]
    msg = QMessageBox(parent)
    msg.setIcon(QMessageBox.Icon.Warning)
    msg.setWindowTitle("Thiếu Model - Cần tải về")
    msg.setText(f"<b>{info['name']}</b>")
    msg.setInformativeText(
        f"<b>Mô tả:</b> {info['description']}<br><br>"
        f"<b>Thư mục cần có:</b><br><code>{model_path}</code><br><br>"
        f"<b>Các file cần tải:</b><br>{', '.join(info['files'][:2])}{'...' if len(info['files']) > 2 else ''}<br><br>"
        f"<b>Hướng dẫn:</b><br>"
        f"1. Truy cập: <a href='{info['hf_url']}'>{info['hf_url']}</a><br>"
        f"2. Click 'Files and versions'<br>"
        f"3. Tải tất cả files về<br>"
        f"4. Giải nén vào thư mục: <code>models/{model_name}/</code><br><br>"
        f"<i>Hoặc chạy script build:</i><br>"
        f"<code>python build-portable/prepare_offline_build.py --download</code>")
    msg.setStandardButtons(QMessageBox.StandardButton.Ok)
    msg.setTextFormat(Qt.TextFormat.RichText)
    msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    msg.exec()
