# transcriber.py - Thin QThread wrapper around core.asr_engine.TranscriberPipeline
# Core logic nằm trong core/asr_engine.py
# Model Eliana chạy engine riêng core/eliana_engine.py (luồng chuẩn của model)

import logging
import os

from PyQt6.QtCore import QThread, pyqtSignal

from core.asr_engine import TranscriberPipeline

logger = logging.getLogger(__name__)


def _use_eliana_engine(model_path, config):
    """Chọn engine Eliana: theo config['asr_engine'] hoặc tên thư mục model."""
    if config.get("asr_engine") == "eliana":
        return True
    try:
        return os.path.basename(os.path.normpath(str(model_path))).lower().startswith("eliana")
    except Exception:
        return False


class TranscriberThread(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(str, dict)
    error = pyqtSignal(str)

    def __init__(self, file_path, model_path, config):
        super().__init__()
        self.file_path = file_path
        self.model_path = model_path
        self.config = config
        self.is_running = True

    def run(self):
        try:
            pipeline_cls = TranscriberPipeline
            if _use_eliana_engine(self.model_path, self.config):
                from core.eliana_engine import ElianaPipeline
                pipeline_cls = ElianaPipeline

            pipeline = pipeline_cls(
                file_path=self.file_path,
                model_path=self.model_path,
                config=self.config,
                progress_callback=self.progress.emit,
                cancel_check=lambda: not self.is_running
            )

            result_data = pipeline.run()

            if result_data is None:
                # Cancelled
                return

            self.finished.emit(result_data["text"], result_data)
            print("[Transcriber] Finished signal emitted successfully")

        except Exception as e:
            self.error.emit(str(e))
            import traceback
            traceback.print_exc()

    def stop(self):
        self.is_running = False
