# core/speaker_enroll.py - Trích vector CAM++ cho hồ sơ giọng nói sau khi diarization.
#
# Chạy trong worker thread lúc dịch file, NGAY SAU khi diarization xong
# (audio 16kHz còn trong RAM, trước khi pipeline giải phóng `del audio`).
#
# Quy tắc chọn cửa sổ mẫu (mỗi người nói, KHÔNG phải cho cả file):
#   - Chỉ lấy phần GIỮA lượt nói (tránh mép chuyển người — lượt chen ngắn
#     hay bị gán nhầm, xem temp/test_natural_turn.py).
#   - Bỏ cửa sổ giao với vùng overlap và lượt quá ngắn.
#   - Cap 12 cửa sổ/người, phân bố qua các lượt khác nhau.
#
# Đường trích xuất BẮT BUỘC dùng `_compute_fbank()` (có _init_fbank() +
# fallback kaldi_native_fbank) — KHÔNG gọi `_compute_fbank_vectorized` trực tiếp
# (các bảng mel/povey là global, chưa init sẽ NameError).
# Đổi bất kỳ tham số trích xuất nào → phải đổi EXTRACT_VERSION để speakers.db
# khóa DB cũ (không trộn vector hai không gian khác nhau).

import hashlib
import os
import threading
import uuid

import numpy as np

from core.speaker_diarization_senko_campp import SAMPLE_RATE, _compute_fbank

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMPP_MODEL_PATH = os.path.join(BASE_DIR, "models", "campp-3dspeaker",
                                "campplus_cn_en_common_200k.onnx")

WINDOW_SEC = 3.0               # cửa sổ mẫu mục tiêu
MIN_TURN_SEC = 2.0             # lượt ngắn hơn → bỏ (đề phòng lượt chen gán nhầm)
MIN_WINDOW_SEC = 1.0           # dưới 1s audio thì không trích (vector yếu)
MAX_WINDOWS_PER_SPEAKER = 12   # cap theo TỪNG NGƯỜI
LONG_TURN_MULT = 3.0           # lượt dài >= 3 cửa sổ → lấy thêm 2 vị trí 25%/75%
OVERLAP_GUARD_SEC = 0.2        # giao overlap quá 0.2s → bỏ cửa sổ
MIN_FBANK_FRAMES = 10          # như senko _extract_embedding

# Phiên bản quy trình trích xuất — một phần của "tương thích" trong speakers.db
EXTRACT_VERSION = "campplus-fbank-povey25-10-cmvn-w3.0-v1"

_campp_lock = threading.Lock()
_campp_session = None


# ═══════════════════════════════ session CAM++ ═══════════════════════════════

def _get_session(num_threads=4, reuse=None):
    """Session ONNX cho trích mẫu hồ sơ. Ưu tiên tái dùng session của diarizer
    senko vừa chạy (cùng contract input 'feats' [N,T,80] → output 'embs' [N,192])."""
    global _campp_session
    if reuse is not None:
        return reuse
    with _campp_lock:
        if _campp_session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(num_threads))
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            opts.enable_cpu_mem_arena = False
            _campp_session = ort.InferenceSession(
                CAMPP_MODEL_PATH, opts, providers=["CPUExecutionProvider"])
            # Warmup như senko initialize() — tránh độ trễ lần chạy đầu
            _campp_session.run(["embs"], {"feats": np.zeros((1, 150, 80), np.float32)})
        return _campp_session


def release_session():
    """Giải phóng session singleton (save_ram)."""
    global _campp_session
    with _campp_lock:
        _campp_session = None


# ═══════════════════════════ chọn cửa sổ theo từng người ═════════════════════

def _seg_fields(seg):
    """Hỗ trợ cả Segment object (.start/.end/.speaker) lẫn dict."""
    if isinstance(seg, dict):
        return float(seg.get("start", 0.0)), float(seg.get("end", 0.0)), seg.get("speaker")
    return float(seg.start), float(seg.end), seg.speaker


def _turn_windows(s, e):
    """Cửa sổ ứng viên cho MỘT lượt nói: phần giữa + (lượt dài) thêm 25%/75%."""
    length = e - s
    if length < MIN_TURN_SEC:
        return []
    w = min(WINDOW_SEC, length)
    mid = (s + e) / 2.0
    out = [(mid - w / 2.0, mid + w / 2.0)]
    if length >= LONG_TURN_MULT * WINDOW_SEC:
        for frac in (0.25, 0.75):
            c = s + length * frac
            out.append((c - WINDOW_SEC / 2.0, c + WINDOW_SEC / 2.0))
    return out


def _overlaps_overlap(w, overlap_regions, guard=OVERLAP_GUARD_SEC):
    for rs, re_ in overlap_regions or []:
        inter = min(w[1], re_) - max(w[0], rs)
        if inter > guard:
            return True
    return False


def select_speaker_windows(segments, overlap_regions=None, audio_duration=None):
    """{speaker_id: [(t0, t1), ...]} — cap MAX_WINDOWS_PER_SPEAKER, phân bố qua lượt."""
    turns_by_spk = {}
    for seg in segments or []:
        s, e, spk = _seg_fields(seg)
        if spk is None:
            continue
        if audio_duration is not None:
            s = max(0.0, min(s, audio_duration))
            e = max(0.0, min(e, audio_duration))
        if e - s >= MIN_TURN_SEC:
            turns_by_spk.setdefault(int(spk), []).append((s, e))

    out = {}
    for spk, turns in turns_by_spk.items():
        turns.sort()
        per_turn = []
        for s, e in turns:
            wins = [w for w in _turn_windows(s, e)
                    if not _overlaps_overlap(w, overlap_regions)]
            if wins:
                per_turn.append(wins)
        # round-robin giữa các lượt → mẫu phân bố đều qua cuộc họp
        chosen, idx = [], 0
        while len(chosen) < MAX_WINDOWS_PER_SPEAKER:
            added = False
            for wins in per_turn:
                if idx < len(wins):
                    chosen.append(wins[idx])
                    added = True
                    if len(chosen) >= MAX_WINDOWS_PER_SPEAKER:
                        break
            if not added:
                break
            idx += 1
        if chosen:
            out[spk] = chosen
    return out


# ═════════════════════════════ trích vector CAM++ ════════════════════════════

def embed_window(session, audio16k):
    """audio float32 16k mono → vector 192-dim L2-normalized (hoặc None)."""
    if audio16k is None or audio16k.shape[0] < int(MIN_WINDOW_SEC * SAMPLE_RATE):
        return None
    try:
        feats = _compute_fbank(audio16k.astype(np.float32))
    except Exception:
        return None
    if feats is None or feats.shape[0] < MIN_FBANK_FRAMES:
        return None
    embs = session.run(["embs"], {"feats": feats[None, :, :].astype(np.float32)})[0][0]
    n = float(np.linalg.norm(embs))
    if n <= 0 or not np.isfinite(n):
        return None
    return (embs / n).astype(np.float32)


def extract_speaker_samples(audio, segments, overlap_regions=None,
                            num_threads=4, reuse_session=None):
    """Trích vector cho từng người nói.

    Trả về {speaker_id: [(emb(192,), t_start, t_end), ...]}; người không có
    cửa sổ đủ điều kiện sẽ không xuất hiện trong kết quả.
    """
    duration = len(audio) / float(SAMPLE_RATE)
    windows = select_speaker_windows(segments, overlap_regions, audio_duration=duration)
    if not windows:
        return {}
    session = _get_session(num_threads=num_threads, reuse=reuse_session)
    result = {}
    for spk, wins in windows.items():
        items = []
        for t0, t1 in wins:
            a0, a1 = int(t0 * SAMPLE_RATE), int(t1 * SAMPLE_RATE)
            emb = embed_window(session, audio[a0:a1])
            if emb is not None:
                items.append((emb, round(t0, 3), round(t1, 3)))
        if items:
            result[spk] = items
    return result


def compute_centroid(embeddings):
    """Centroid = mean các vector rồi L2-normalize lại."""
    m = np.mean(np.stack([np.asarray(e, dtype=np.float32) for e in embeddings]), axis=0)
    n = float(np.linalg.norm(m))
    return m / n if n > 0 else m


def auto_label_samples(samples, db, threshold, margin):
    """Tự nhận diện hồ sơ cho các cụm mẫu.

    samples: {speaker_id: [(emb, t0, t1), ...]}
    Trả về (names, colors, matches):
      names/colors = {str(spk): giá trị} cho các cụm KHỚP CHẮC (threshold + margin
      + nhất quán cụm + ≥2 mẫu). matches = {spk: {status, suggestion, score}}
      — cụm chưa chắc vẫn có suggestion để dialog gợi ý khi user bấm nhãn.
    """
    from core.speaker_profile import (cluster_consistency, load_embeddings_for_match,
                                      match_centroid)
    names, colors, matches = {}, {}, {}
    if not samples or db is None or not db.writable:
        return names, colors, matches
    profiles = load_embeddings_for_match(db)
    if not profiles:
        return names, colors, matches
    speakers = {s["id"]: s for s in db.list_speakers()}
    for spk, items in samples.items():
        embs = np.stack([it[0] for it in items])
        ok, kept = cluster_consistency(embs)
        entry = {"status": "uncertain", "suggestion": None, "score": None}
        if ok and len(kept) >= 2:
            cent = compute_centroid([embs[i] for i in kept])
            m = match_centroid(cent, profiles, threshold, margin)
            entry["score"] = m["score"]
            row = speakers.get(m["profile_id"])
            if row:
                entry["suggestion"] = row["name"]
                entry["profile_id"] = row["id"]
                if m["ok"]:
                    entry["status"] = "matched"
                    names[str(spk)] = row["name"]
                    if row.get("color"):
                        colors[str(spk)] = row["color"]
        matches[spk] = entry
    return names, colors, matches


# ═════════════════════════════ tiện ích audio/rec id ═════════════════════════

def compute_recording_id(path):
    """Định danh bản ghi ổn định giữa các lần mở lại file (path + size)."""
    if not path:
        return uuid.uuid4().hex[:16]
    try:
        st = os.stat(path)
        basis = f"{os.path.abspath(path)}|{st.st_size}"
    except OSError:
        basis = os.path.abspath(path)
    return hashlib.sha1(basis.encode("utf-8", "replace")).hexdigest()[:16]


def load_audio_16k(path):
    """Đọc audio 16kHz mono float32 (dùng cho WAV cache playback của desktop)."""
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Audio {sr}Hz != {SAMPLE_RATE}Hz — cần WAV 16kHz")
    return np.ascontiguousarray(data, dtype=np.float32)
