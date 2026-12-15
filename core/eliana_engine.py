# -*- coding: utf-8 -*-
"""Eliana-ASR-1.0-vi — engine riêng chạy theo luồng chuẩn của model.

Luồng chuẩn (theo adapter eliana.py trong github.com/nhathoang0110/vi-asr-bench):
  mono 16 kHz float32
  -> `eliana_asr.audio.split_long`: chia tại chỗ lặng nhất trước mỗi mốc 28 s
  -> batch theo `batch_seconds=600` (sort theo độ dài, pad)
  -> `model(padded, lengths, chunk_frames=None)`: offline, reader thấy cả piece
  -> greedy CTC (blank=0, gộp frame lặp, bỏ blank)

Decode chỉ có greedy CTC duy nhất trong gói (decoding.py) — không có beam hay
mức greedy 2/4 nên dùng đúng default.

Timestamp chuẩn: CTC frame alignment. Mỗi frame = 40 ms (25 fps; FRAME_SAMPLES
= 640 mẫu). Token được phát ra tại frame argmax đầu tiên của chuỗi lặp
(khác blank, khác frame trước) -> thời điểm token = frame * 0.04 + offset piece.
Word = nhóm unit SentencePiece bắt đầu bằng '▁' (greedy_ctc gốc bỏ frame index
nên gói không trả timestamp; engine này giữ lại frame index khi greedy).

Không dùng chung state với zipformer pipeline; interface result giống
TranscriberPipeline.run() để tab_file/web dùng lại nguyên UI.
"""

import logging
import os
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

ELIANA_MODEL_ID = "Eliana-ASR-2.0-vi"
ELIANA_MODEL_PREFIX = "eliana-asr"   # match cả các version sau (so sánh lowercase)
FRAME_SECONDS = 0.04          # 1 encoder/reader frame = 40 ms (25 fps)
BATCH_SECONDS = 600.0         # như adapter chuẩn: batch tối đa 600 giây audio đã pad

_model_cache = {}
_model_cache_lock = threading.Lock()


def clear_eliana_cache():
    """Giải phóng model (save_ram)."""
    with _model_cache_lock:
        _model_cache.clear()
    import gc
    gc.collect()


def _get_model(model_path, progress_callback=None, execution_provider="cpu"):
    """Load ElianaASR từ thư mục local (cache theo path)."""
    from eliana_asr import ElianaASR

    key = os.path.normpath(model_path)
    with _model_cache_lock:
        if key in _model_cache:
            return _model_cache[key]
    if progress_callback:
        progress_callback("PHASE:Init|Đang khởi tạo mô hình Eliana|30")

    device = "cpu"
    if str(execution_provider or "cpu").lower() not in ("cpu", "none", "off"):
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            pass
    # num_threads=None: gói tự chọn min(torch default, 8) cho offline
    model = ElianaASR.from_pretrained(model_path, device=device)
    if progress_callback:
        progress_callback("PHASE:Init|Đã khởi tạo mô hình Eliana|60")
    with _model_cache_lock:
        _model_cache[key] = model
    return model


def _greedy_ctc_timestamped(logits, lengths, blank_penalty=0.0):
    """Greedy CTC giữ lại frame index + xác suất token.

    logits (batch, frames, units), lengths (batch,) -> list[list[(frame, unit_id, prob)]].
    Giống `eliana_asr.decoding.greedy_ctc` nhưng không bỏ frame: token được phát
    ra tại frame argmax đầu tiên của chuỗi lặp (frame đầu khác blank, khác frame
    liền trước) — đây là alignment chuẩn của CTC.
    blank_penalty: trừ vào blank logit trước argmax — mirror đúng `penalize_blank`
    của gói (model 2.0 dùng 0.75 cố định; 1.0 là 0). Confidence vẫn tính trên
    logits gốc (posterior thật của token được chọn).
    """
    import torch
    if blank_penalty:
        penalized = logits.float().clone()
        penalized[..., 0] -= blank_penalty
        best = penalized.argmax(dim=-1)
    else:
        best = logits.argmax(dim=-1)
    results = []
    for row_idx, (row, length) in enumerate(zip(best, lengths.tolist())):
        if length == 0:
            results.append([])
            continue
        frames = row[:length]
        # xác suất của token được chọn ở mỗi frame (CTC posterior, logits gốc)
        conf = logits[row_idx, :length].softmax(dim=-1).gather(1, frames.unsqueeze(1)).squeeze(1)
        keep = frames != 0  # BLANK_ID = 0
        keep[1:] &= frames[1:] != frames[:-1]
        idx = keep.nonzero(as_tuple=True)[0]
        results.append([(int(i), int(frames[i]), float(conf[i])) for i in idx.tolist()])
    return results


def _units_to_words(asr, piece_units, piece_offset_s):
    """Unit ids (kèm frame/prob) của 1 piece -> list word dict có timestamp.

    Word = nhóm unit bắt đầu bằng '▁' (SentencePiece); text decode bằng chính
    `units.decode` của gói để viết nhất quán với đầu ra chuẩn.
    """
    words = []
    cur_ids, cur_frames, cur_probs = [], [], []

    def flush():
        if not cur_ids:
            return
        text = asr.units.decode(cur_ids).strip()
        if text:
            start = piece_offset_s + cur_frames[0] * FRAME_SECONDS
            end = piece_offset_s + (cur_frames[-1] + 1) * FRAME_SECONDS
            words.append({
                "text": text, "start": start, "end": end,
                "local_start": start, "local_end": end,
                "prob": sum(cur_probs) / len(cur_probs), "_ent": None,
            })
        del cur_ids[:], cur_frames[:], cur_probs[:]

    for frame, uid, prob in piece_units:
        piece_str = asr.units._processor.id_to_piece(uid)
        if piece_str.startswith("▁") and cur_ids:
            flush()
        cur_ids.append(uid)
        cur_frames.append(frame)
        cur_probs.append(prob)
    flush()
    return words


def _decode_waveforms_timestamped(asr, waveforms):
    """Batch decode nhiều waveform (như `_decode_waveforms` gốc của gói) nhưng
    trả về word dict có timestamp thay vì unit ids."""
    import torch
    from eliana_asr.audio import split_long, SAMPLE_RATE

    pieces = []
    offsets = []  # offset giây của từng piece trong waveform tương ứng
    for idx, wave in enumerate(waveforms):
        base = 0.0
        for piece in split_long(wave, asr.max_seconds):
            pieces.append((idx, piece))
            offsets.append(base)
            base += len(piece) / SAMPLE_RATE

    order = sorted(range(len(pieces)), key=lambda p: len(pieces[p][1]))
    decoded: list = [None] * len(pieces)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and len(pieces[order[stop]][1]) * (stop - start + 1) <= BATCH_SECONDS * SAMPLE_RATE:
            stop += 1
        batch = [pieces[position][1] for position in order[start:stop]]
        lengths = torch.tensor([len(wave) for wave in batch])
        padded = torch.zeros(len(batch), int(lengths.max()))
        for row, wave in enumerate(batch):
            padded[row, : len(wave)] = torch.from_numpy(np.ascontiguousarray(wave))
        with torch.inference_mode(), asr.autocast():
            logits, frames = asr.model(padded.to(asr.device), lengths.to(asr.device), chunk_frames=None)
        bp = float(getattr(asr, "blank_penalty", 0.0) or 0.0)
        for position, units in zip(order[start:stop], _greedy_ctc_timestamped(logits, frames, bp)):
            decoded[position] = units
        start = stop

    result = [[] for _ in waveforms]
    for (idx, _), offset, units in zip(pieces, offsets, decoded):
        result[idx].extend(_units_to_words(asr, units, offset))
    return result


class ElianaPipeline:
    """Pipeline ASR bằng Eliana, interface tương thích TranscriberPipeline."""

    def __init__(self, file_path, model_path, config,
                 progress_callback=None, cancel_check=None):
        self.file_path = file_path
        self.model_path = model_path
        self.config = config or {}
        self.progress_callback = progress_callback or (lambda msg: None)
        self.cancel_check = cancel_check or (lambda: False)

    def _emit(self, msg):
        self.progress_callback(msg)

    def run(self):
        start_time = time.time()
        self._emit("PHASE:Init|Đang khởi tạo mô hình Eliana|0")
        try:
            return self._run()
        finally:
            # save_ram: unload model sau mỗi file (chỉ khi CPU, như pipeline chính)
            provider = str(self.config.get("execution_provider") or "cpu").lower()
            if self.config.get("save_ram", False) and provider in ("cpu", "none", "off"):
                clear_eliana_cache()

    def _run(self):
        start_time = time.time()
        timing_details = {
            "upload_convert": 0.0,
            "transcription": 0.0,
            "sentence_segmentation": 0.0,
            "punctuation": 0.0,
            "alignment": 0.0,
            "diarization": 0.0,
            "quality": 0.0,
        }

        model = _get_model(self.model_path, self._emit,
                           self.config.get("execution_provider", "cpu"))

        # --- Load audio: cùng đường của phần mềm (ffmpeg pipe + soxr_hq) ---
        self._emit("PHASE:LoadAudio|Đang đọc file audio|0")
        from core.asr_engine import load_audio
        load_start = time.time()
        audio = load_audio(self.file_path,
                           progress_callback=lambda msg: self._emit(f"PHASE:LoadAudio|{msg}|35"),
                           res_type=self.config.get("resample_quality", "soxr_hq"))
        timing_details["upload_convert"] = time.time() - load_start \
            + float(self.config.get("_pre_convert_time", 0.0) or 0.0)
        total_samples = len(audio)
        self._emit(f"PHASE:LoadAudio|Đã tải audio ({timing_details['upload_convert']:.1f}s)|100")

        # --- Transcribe theo luồng chuẩn (split_long 28s + batch + greedy CTC) ---
        self._emit("PHASE:Transcription|Đang chuyển thành văn bản (Eliana)|0")
        transcribe_start = time.time()
        all_words = _decode_waveforms_timestamped(model, [audio])[0]
        if self.cancel_check():
            return None
        timing_details["transcription"] = time.time() - transcribe_start
        self._emit("PHASE:Transcription|Đang chuyển thành văn bản (Eliana)|100")
        logger.info(f"[Eliana] {len(all_words)} words "
                    f"({timing_details['transcription']:.1f}s decode)")

        # --- Segments: tách theo khoảng lặng (gap > 0.8s hoặc > 15 từ), cùng
        #     logic nhánh no-punctuation của TranscriberPipeline ---
        self._emit("PHASE:Align|Đang căn chỉnh thời gian|0")
        align_start = time.time()
        final_segments = []
        current_words, current_start, seg_start_idx = [], -1, 0
        for i, w in enumerate(all_words):
            if current_start == -1:
                current_start = w["start"]
                seg_start_idx = i
            current_words.append(w["text"])
            is_pause = i < len(all_words) - 1 and (all_words[i + 1]["start"] - w["end"] > 0.8)
            if is_pause or len(current_words) > 15:
                final_segments.append({
                    "text": " ".join(current_words).strip(),
                    "start": current_start,
                    "end": w["end"],
                    "raw_words": all_words[seg_start_idx:i + 1],
                })
                current_words = []
                current_start = -1
        if current_words:
            final_segments.append({
                "text": " ".join(current_words).strip(),
                "start": current_start,
                "end": all_words[-1]["end"],
                "raw_words": all_words[seg_start_idx:],
            })

        # Chia nhỏ segment >12s (giữ raw_words) — như pipeline chính
        if final_segments:
            from core.asr_engine import split_long_segments
            final_segments = split_long_segments(final_segments, max_duration=12.0,
                                                 preserve_raw_words=True)
        timing_details["alignment"] = time.time() - align_start
        self._emit("PHASE:Align|Đang căn chỉnh thời gian|100")

        full_text = " ".join(seg["text"] for seg in final_segments).strip()
        word_probs = [w.get("prob") for w in all_words if w.get("prob") is not None]
        asr_confidence = float(np.mean(word_probs)) if word_probs else None

        total_duration = time.time() - start_time
        self._emit("PHASE:Complete|Hoàn tất|100")

        timing_info = {
            "transcription": timing_details["transcription"],
            "restoration": 0.0,
            "total": total_duration,
            "upload_convert": timing_details["upload_convert"],
            "transcription_detail": timing_details["transcription"],
            "sentence_segmentation": timing_details["sentence_segmentation"],
            "punctuation": timing_details["punctuation"],
            "alignment": timing_details["alignment"],
            "diarization": timing_details["diarization"],
            "quality": timing_details["quality"],
        }

        return {
            "text": full_text,
            "segments": final_segments,
            "timing": timing_info,
            "paragraphs": [],
            "has_speaker_diarization": False,
            "speaker_segments_raw": [],
            "duration_sec": total_samples / 16000.0 if total_samples > 0 else 0.0,
            "speaker_names": {},
            "asr_confidence": asr_confidence,
            "quality_info": None,
            "execution_provider": self.config.get("execution_provider", "cpu"),
            "stage_execution_providers": {},
            "asr_provider_info": {},
        }

    # save_ram: gọi sau khi run() xong (tab_file/web có thể gọi trực tiếp)
    @staticmethod
    def release_model():
        clear_eliana_cache()
