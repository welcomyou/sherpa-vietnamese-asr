# core/speaker_profile.py - Hồ sơ giọng nói (speakers.db) cho nhận diện người nói giữa các bản ghi.
# KHÔNG import PyQt6 - pure Python (dùng chung Desktop & Web sau này).
#
# Lưu vector CAM++ 192-dim (L2-normalized, float32 → BLOB 768 byte) theo từng người.
# So khớp bằng cosine (mean top-5) với ngưỡng + margin.
#
# DB nhỏ, ghi lẻ tẻ → journal mặc định của SQLite (KHÔNG WAL) để chép thẳng
# speakers.db sang thư mục khác được sau khi đóng app. Cần bản sao khi app còn
# mở → dùng export_to() (SQLite backup API).
#
# Tương thích: model CAM++ hoặc tham số trích xuất đổi → khóa cả ghi lẫn
# auto-match (vẫn đọc được tên) để không trộn vector hai không gian khác nhau.

import hashlib
import os
import sqlite3
import threading
from datetime import datetime

import numpy as np

SCHEMA_VERSION = 1
EMBED_DIM = 192
MODEL_ID = "campplus_cn_en_common_200k"
DEFAULT_MATCH_THRESHOLD = 0.55
DEFAULT_MATCH_MARGIN = 0.05
MAX_SAMPLES_PER_SPEAKER = 30
DEDUPE_GAP_SEC = 0.75          # hai cửa sổ cùng bản ghi chênh < 0.75s coi là trùng

# Màu mặc định gán cho hồ sơ mới (đồng bộ tinh thần SPEAKER_COLOR_PALETTE ở UI;
# core không import PyQt nên giữ bản sao riêng).
DEFAULT_PROFILE_COLORS = [
    '#4FC3F7', '#81C784', '#FFB74D', '#E57373', '#BA68C8',
    '#FFD54F', '#4DD0E1', '#F06292', '#A1887F', '#90A4AE',
]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_db_path():
    """Đường dẫn DB mặc định — tương đối theo thư mục app (chép theo folder)."""
    return os.path.join(BASE_DIR, "data", "speakers.db")


_model_sha_cache = {}


def compute_model_sha256(model_path):
    """SHA-256 của file model CAM++ — tính 1 lần rồi cache."""
    key = os.path.abspath(model_path or "")
    if key in _model_sha_cache:
        return _model_sha_cache[key]
    h = hashlib.sha256()
    try:
        with open(key, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
    except OSError:
        digest = "missing"
    _model_sha_cache[key] = digest
    return digest


class SpeakerProfileDB:
    """SQLite speakers.db — 1 connection + lock, transaction ngắn cho mọi ghi."""

    def __init__(self, db_path=None):
        self.db_path = os.path.abspath(db_path or default_db_path())
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # Journal mặc định (rollback journal) — KHÔNG WAL: file .db tự hoàn chỉnh
        # khi đóng app, chép sang máy khác là dùng được ngay.
        self._conn.execute("PRAGMA journal_mode=DELETE")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # Thông tin tương thích — do bind_compatibility() điền
        self.model_id = None
        self.model_sha256 = None
        self.extract_version = None
        self.incompatible_reason = None
        self._init_schema()

    # ─────────────────────────── schema / compat ───────────────────────────

    def _init_schema(self):
        with self._lock, self._conn:
            c = self._conn
            c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            c.execute("""CREATE TABLE IF NOT EXISTS speakers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                color TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1)""")
            c.execute("""CREATE TABLE IF NOT EXISTS speaker_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL,
                source TEXT NOT NULL DEFAULT 'enroll',
                recording_id TEXT,
                t_start REAL,
                t_end REAL,
                created_at TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_emb_speaker ON speaker_embeddings(speaker_id)")
            now = datetime.now().isoformat(timespec="seconds")
            c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?)",
                      (str(SCHEMA_VERSION),))
            c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('created_by_version', ?)",
                      (get_version_str(),))
            c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('match_threshold', ?)",
                      (str(DEFAULT_MATCH_THRESHOLD),))
            c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('match_margin', ?)",
                      (str(DEFAULT_MATCH_MARGIN),))

    def bind_compatibility(self, model_path, extract_version):
        """Ghi (lần đầu) rồi đối chiếu hash model + phiên bản trích xuất.

        Trả về (ok, reason). Khi không ok → writable = False (đọc tên vẫn được).
        """
        sha = compute_model_sha256(model_path)
        with self._lock, self._conn:
            c = self._conn
            for key, value in (("model_id", MODEL_ID), ("model_sha256", sha),
                               ("extract_version", str(extract_version)),
                               ("embed_dim", str(EMBED_DIM))):
                c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES(?, ?)", (key, value))
            self.model_id = self._get_meta("model_id")
            self.model_sha256 = self._get_meta("model_sha256")
            self.extract_version = self._get_meta("extract_version")
        if self._get_meta("schema_version") not in (str(SCHEMA_VERSION), None):
            self.incompatible_reason = (
                f"speakers.db phiên bản schema cũ ({self._get_meta('schema_version')}), "
                f"phần mềm cần {SCHEMA_VERSION}")
        elif self.model_id != MODEL_ID:
            self.incompatible_reason = f"DB tạo bằng model khác ({self.model_id})"
        elif self.model_sha256 != sha:
            self.incompatible_reason = "model CAM++ khác với lúc tạo DB (hash lệch)"
        elif self.extract_version != str(extract_version):
            self.incompatible_reason = (
                f"quy trình trích xuất khác DB ({self.extract_version} != {extract_version})")
        else:
            self.incompatible_reason = None
        return (self.incompatible_reason is None, self.incompatible_reason)

    def _get_meta(self, key):
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    @property
    def writable(self):
        """False khi schema/model/tham số trích xuất lệch → chỉ đọc tên."""
        return self.incompatible_reason is None

    # ─────────────────────────────── speakers ──────────────────────────────

    def list_speakers(self, include_inactive=False):
        """[(id, name, color, sample_count, created_at, updated_at)]"""
        q = ("SELECT s.id, s.name, s.color, s.created_at, s.updated_at, "
             "(SELECT COUNT(*) FROM speaker_embeddings e WHERE e.speaker_id = s.id) AS n "
             "FROM speakers s")
        if not include_inactive:
            q += " WHERE s.active = 1"
        q += " ORDER BY s.name COLLATE NOCASE"
        with self._lock:
            return [dict(r) for r in self._conn.execute(q).fetchall()]

    def saved_names(self):
        """Danh sách tên hồ sơ (cho dialog gán tên)."""
        return [s["name"] for s in self.list_speakers()]

    def find_speaker_by_name(self, name):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM speakers WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
        return dict(row) if row else None

    def create_speaker(self, name, color=None):
        """Lấy hồ sơ theo tên (tạo mới nếu chưa có). Trả về dict speakers row."""
        name = (name or "").strip()
        if not name:
            raise ValueError("Tên người nói trống")
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO speakers(name, color, created_at, updated_at) "
                "VALUES(?,?,?,?) ON CONFLICT(name) DO NOTHING", (name, color, now, now))
        spk = self.find_speaker_by_name(name)
        if color and spk["color"] != color:
            self.update_speaker(spk["id"], color=color)
            spk["color"] = color
        return spk

    def update_speaker(self, speaker_id, name=None, color=None):
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._conn:
            if name is not None:
                self._conn.execute(
                    "UPDATE speakers SET name=?, updated_at=? WHERE id=?", (name, now, speaker_id))
            if color is not None:
                self._conn.execute(
                    "UPDATE speakers SET color=?, updated_at=? WHERE id=?", (color, now, speaker_id))

    def delete_speaker(self, speaker_id):
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM speaker_embeddings WHERE speaker_id=?", (speaker_id,))
            self._conn.execute("DELETE FROM speakers WHERE id=?", (speaker_id,))

    # ────────────────────────────── samples ────────────────────────────────

    def list_samples(self, speaker_id):
        """[{id, embedding(np.float32), source, recording_id, t_start, t_end, created_at}]"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM speaker_embeddings WHERE speaker_id=? ORDER BY id",
                (speaker_id,)).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r["id"],
                "embedding": np.frombuffer(r["embedding"], dtype=np.float32).copy(),
                "source": r["source"],
                "recording_id": r["recording_id"],
                "t_start": r["t_start"],
                "t_end": r["t_end"],
                "created_at": r["created_at"],
            })
        return out

    def add_samples(self, speaker_id, samples, source="enroll", max_total=MAX_SAMPLES_PER_SPEAKER):
        """Chèn mẫu + prune cap trong MỘT transaction ngắn.

        samples: [(emb(np.float32 192 L2-norm), recording_id, t_start, t_end)]
        Trả về list row_id vừa chèn (dùng cho undo). Bỏ qua mẫu trùng
        (cùng recording_id, cửa sổ chồng nhau).
        """
        if not self.writable:
            raise RuntimeError(f"speakers.db không cho ghi: {self.incompatible_reason}")
        inserted_ids = []
        with self._lock:
            existing = [(r["recording_id"], r["t_start"], r["t_end"])
                        for r in self._conn.execute(
                            "SELECT recording_id, t_start, t_end FROM speaker_embeddings "
                            "WHERE speaker_id=?", (speaker_id,)).fetchall()]
            now = datetime.now().isoformat(timespec="seconds")
            with self._conn:
                for emb, rec_id, t0, t1 in samples:
                    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
                    if vec.shape[0] != EMBED_DIM:
                        continue
                    n = float(np.linalg.norm(vec))
                    if n <= 0 or not np.isfinite(n):
                        continue
                    vec = vec / n
                    t0 = float(t0) if t0 is not None else None
                    t1 = float(t1) if t1 is not None else None
                    dup = False
                    for erec, et0, et1 in existing:
                        if erec == rec_id and et0 is not None and t0 is not None:
                            if abs(t0 - et0) < DEDUPE_GAP_SEC:
                                dup = True
                                break
                    if dup:
                        continue
                    cur = self._conn.execute(
                        "INSERT INTO speaker_embeddings(speaker_id, embedding, source, "
                        "recording_id, t_start, t_end, created_at) VALUES(?,?,?,?,?,?,?)",
                        (speaker_id, vec.astype(np.float32).tobytes(), source,
                         rec_id, t0, t1, now))
                    inserted_ids.append(cur.lastrowid)
                    existing.append((rec_id, t0, t1))
            if inserted_ids:
                self._prune_samples(speaker_id, max_total)
        return inserted_ids

    def _prune_samples(self, speaker_id, max_total):
        """Hard cap max_total mẫu MỚI NHẤT. Khi phải xóa, ưu tiên xóa mẫu của
        bản ghi đang có nhiều mẫu (giữ đa dạng điều kiện thu âm); chỉ xóa mẫu
        DUY NHẤT của một bản ghi khi đã hết lựa chọn khác."""
        from collections import Counter
        rows = self._conn.execute(
            "SELECT id, recording_id FROM speaker_embeddings WHERE speaker_id=? "
            "ORDER BY id DESC", (speaker_id,)).fetchall()
        if len(rows) <= max_total:
            return
        excess = rows[max_total:]
        rec_count = Counter(r["recording_id"] for r in rows)
        del_ids, need = set(), len(excess)
        # pass 1: ưu tiên bản ghi nhiều mẫu
        for r in excess:
            if need <= 0:
                break
            if rec_count[r["recording_id"]] > 1:
                del_ids.add(r["id"])
                rec_count[r["recording_id"]] -= 1
                need -= 1
        # pass 2: còn thiếu chỗ → xóa cả mẫu đơn (cũ nhất trước)
        for r in reversed(excess):
            if need <= 0:
                break
            if r["id"] not in del_ids:
                del_ids.add(r["id"])
                rec_count[r["recording_id"]] -= 1
                need -= 1
        if del_ids:
            self._conn.executemany("DELETE FROM speaker_embeddings WHERE id=?",
                                   [(i,) for i in del_ids])

    def remove_sample_ids(self, row_ids):
        """Xóa đúng các row (undo gán nhầm)."""
        if not row_ids:
            return
        with self._lock, self._conn:
            self._conn.executemany("DELETE FROM speaker_embeddings WHERE id=?",
                                   [(int(i),) for i in row_ids])

    def count_samples(self, speaker_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM speaker_embeddings WHERE speaker_id=?",
                (speaker_id,)).fetchone()
        return row["n"]

    # ─────────────────────────────── export ────────────────────────────────

    def export_to(self, dest_path):
        """Bản sao DB nhất quán ngay cả khi app đang mở (SQLite backup API)."""
        dest_path = os.path.abspath(dest_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with self._lock:
            dest = sqlite3.connect(dest_path)
            try:
                self._conn.backup(dest)
            finally:
                dest.close()
        return dest_path

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


def get_version_str():
    """Version phần mềm đang chạy (ghi vào meta.created_by_version)."""
    try:
        from core.version import get_version
        return get_version()
    except Exception:
        return "unknown"


# ═══════════════════════ matching & consistency (pure numpy, ngoài DB) ═══════════════════════

def load_embeddings_for_match(db):
    """Đọc toàn bộ vector theo hồ sơ ra khỏi DB (copy) — tính cosine ngoài lock."""
    profiles = {}
    for spk in db.list_speakers():
        embs = [s["embedding"] for s in db.list_samples(spk["id"])]
        if embs:
            profiles[spk["id"]] = np.stack(embs)
    return profiles


def match_centroid(centroid, profiles_embs, threshold=DEFAULT_MATCH_THRESHOLD,
                   margin=DEFAULT_MATCH_MARGIN, top_k=5):
    """So centroid cụm (L2-norm) với các hồ sơ.

    Điểm hồ sơ = mean top-k cosine. Chấp nhận khi best >= threshold VÀ
    (không có hồ sơ khác hoặc best - second >= margin).
    Trả về dict {profile_id, name, score, second_score, ok}.
    """
    scores = []
    for pid, embs in profiles_embs.items():
        sims = embs @ centroid                     # embs đã L2-norm → dot = cosine
        k = min(top_k, sims.shape[0])
        scores.append((float(np.sort(sims)[::-1][:k].mean()), pid))
    if not scores:
        return {"profile_id": None, "name": None, "score": 0.0,
                "second_score": None, "ok": False}
    scores.sort(reverse=True)
    best_score, best_pid = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else None
    ok = best_score >= threshold
    if ok and second_score is not None:
        ok = (best_score - second_score) >= margin
    return {"profile_id": best_pid, "name": None, "score": round(best_score, 4),
            "second_score": None if second_score is None else round(second_score, 4),
            "ok": bool(ok)}


def cluster_consistency(embs, outlier_sim=0.30, split_sim=0.50):
    """Kiểm cửa sổ mẫu của một cụm có nhất quán (một giọng) hay không.

    Trả về (consistent: bool, kept_idx: list[int]):
    - Bỏ mẫu outlier (đồng thuận với phần còn lại < outlier_sim).
    - Cụm chia 2 nhóm giọng mâu thuẫn (mỗi nhóm ≥2 cửa sổ tự khớp nhóm của nó)
      → inconsistent — dấu hiệu diarization gộp nhầm 2 người.
    - 1 mẫu duy nhất: coi là consistent (caller quyết định có dùng không).
    """
    embs = np.asarray(embs, dtype=np.float32)
    n = embs.shape[0]
    if n == 0:
        return False, []
    if n == 1:
        return True, [0]
    sims = embs @ embs.T
    consensus = (sims.sum(axis=1) - np.diag(sims)) / (n - 1)
    kept = [i for i in range(n) if consensus[i] >= outlier_sim]
    if not kept:
        # toàn bộ yếu → lấy mẫu đồng thuận nhất để tối thiểu vẫn có gì đó
        kept = [int(np.argmax(consensus))]
    if len(kept) >= 3:
        ref = max(kept, key=lambda i: consensus[i])
        grp = [i for i in kept if sims[ref, i] >= split_sim]
        rest = [i for i in kept if i not in set(grp)]
        if 0 < len(grp) < len(kept) and len(rest) >= 2:
            b = embs[rest]
            bsims = b @ b.T
            bn = b.shape[0]
            b_consensus = (bsims.sum(axis=1) - np.diag(bsims)) / (bn - 1)
            if float(b_consensus.min()) >= split_sim:
                return False, kept          # 2 nhóm giọng rõ rệt → không tự điền
    return True, kept


# ═══════════════════════════════════ singleton ═══════════════════════════════════

_db_cache = {}
_db_cache_lock = threading.Lock()


def get_profile_db(db_path=None):
    """DB dùng chung trong tiến trình theo path (Desktop mở 1 lần, tái dùng)."""
    path = os.path.abspath(db_path or default_db_path())
    with _db_cache_lock:
        db = _db_cache.get(path)
        if db is None:
            db = SpeakerProfileDB(path)
            _db_cache[path] = db
        return db


def close_all_dbs():
    with _db_cache_lock:
        for db in _db_cache.values():
            db.close()
        _db_cache.clear()
