"""D1 -> D3 -> D5. Chỉ xuất lô cục bộ khi người vận hành yêu cầu rõ ràng.

Nguồn duy nhất là SQLite đã dừng ghi và danh mục thật TV1 đã duyệt. Không
chạy trình mô phỏng, ghi nhật ký tin nhắn, sửa tập chia hoặc huấn luyện.
"""
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata
from uuid import UUID


LABELS = {"spam": ("ham", "spam"), "offensive": ("NOT", "OFF")}
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
LINK = re.compile(r"(?<!\w)(?:(?:https?://|www\.)[^\s<>]+|url\b)", re.I)
HANDLE = re.compile(r"(?<![\w@])@[\w]+")
TAIL = ".,!?;:)]}'\"…"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _pending(reason):
    return {"state": "pending", "reason": reason, "count": 0, "paths": {}}


def _normalize(text):
    # Cùng thứ tự với Task1/src/preprocess.py và Task2/src/models/bundle.py.
    def url(match):
        token = match.group()
        return "url" + token[len(token.rstrip(TAIL)):]
    s = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return " ".join(HANDLE.sub("@user", LINK.sub(url, s)).split())


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _catalog(path):
    items, refs = {}, set()
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            _check(isinstance(row, dict) and row.get("approved") is True
                   and row.get("anonymized") is True and row.get("task") in LABELS
                   and all(isinstance(row.get(k), str) and ID.fullmatch(row[k])
                           for k in ("sample_id", "source_ref"))
                   and isinstance(row.get("text"), str) and 1 <= len(row["text"].strip()) <= 500,
                   f"Danh mục không hợp lệ hoặc chưa duyệt ở dòng {n}.")
            key, ref = row["sample_id"], (row["task"], row["source_ref"])
            _check(key not in items and ref not in refs, f"Trùng mã danh mục ở dòng {n}.")
            row["text"] = row["text"].strip()
            items[key] = row
            refs.add(ref)
    return items


def _inventory(tv1, tv2, versions):
    manifest = _read(tv1 / "data/manifest.json")
    evidence = tv2 / "evidence"
    current = _read(evidence / "versions.json")
    c1 = _read(evidence / "c1_approved.json")
    _check(manifest["version"] == "tv1-v1" and
           current["dataset_id"] == manifest["dataset_id"] == c1["dataset_id"]
           and current["c1_sha256"] == _sha(evidence / "c1_approved.json")
           and c1["approved_by_tv2"] is True, "Lệch phiên bản dữ liệu hoặc quyết định C1.")
    ids = {t: current["tasks"][t]["model_id"] for t in LABELS}
    if "tasks" in versions:
        _check(versions["dataset_id"] == current["dataset_id"], "Sai mã dữ liệu TV2.")
        versions = {t: versions["tasks"][t]["model_id"] for t in LABELS}
    _check(ids == versions, "Hai phiên bản không khớp C3.")
    reserved_ids, reserved_hashes = set(), set()
    for task, names in LABELS.items():
        spec = manifest["tasks"][task]
        _check(spec["labels"] == current["tasks"][task]["labels"] == dict(zip(names, (0, 1))),
               "Sai ánh xạ nhãn TV1 và TV2.")
        # Chỉ đọc chỉ mục ID và mã băm, không mở nội dung validation hay test.
        path = tv1 / f"data/splits/{task}.csv"
        _check(_sha(path) == spec["index_sha256"], "Sai mã băm chỉ mục TV1.")
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        keys, hashes = {r["id"] for r in rows}, {r["text_sha256"] for r in rows}
        _check(len(keys) == len(hashes) == len(rows) == spec["clean_n"]
               and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
               and Counter(r["split"] for r in rows) == {k: v["n"] for k, v in spec["splits"].items()},
               "Chỉ mục TV1 thiếu, trùng hoặc sai tập chia.")
        reserved_ids.update(keys)
        reserved_hashes.update(hashes)
    return ids, reserved_ids, reserved_hashes


def _reviews(db):
    # immutable không đọc WAL. Từ chối dữ liệu chưa được ghi hết vào tệp chính.
    def stable():
        for suffix in ("-wal", "-journal"):
            side = Path(str(db) + suffix)
            _check(not side.exists() or not side.stat().st_size,
                   "Hãy dừng API và lấy bản sao SQLite nhất quán trước khi xuất.")
        return _sha(db)

    before = stable()
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        _check(conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
               and conn.execute("PRAGMA foreign_key_check").fetchone() is None,
               "SQLite chưa toàn vẹn.")
        records = conn.execute("""
            SELECT f.*, m.sample_id, m.source_ref, m.source_task, m.source_digest,
                   m.spam, m.offensive, m.spam_version, m.offensive_version
            FROM feedback f JOIN messages m ON f.message_id=m.message_id
            WHERE f.status='approved' AND f.task=m.source_task AND m.sample_id IS NOT NULL
            ORDER BY f.rowid
        """).fetchall()
    _check(stable() == before, "SQLite thay đổi khi đang đọc.")
    return records


def _eligible(reviews, catalog, inventory):
    versions, reserved_ids, reserved_hashes = inventory
    groups = defaultdict(list)
    for r in reviews:
        src = catalog.get(r["sample_id"])
        if not src or any(r[t + "_version"] != v for t, v in versions.items()):
            continue
        fields = [src[k] for k in ("sample_id", "source_ref", "task", "text")]
        digest = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()
        task, key = src["task"], r["feedback_id"]
        _check(r["source_ref"] == src["source_ref"] and r["task"] == task
               and r["source_digest"] == digest, "Mẫu đã đổi hoặc không khớp dấu vân tay SQLite.")
        try:
            valid = (all(str(UUID(r[k])) == r[k] for k in ("message_id", "feedback_id"))
                     and r["version"] == versions[task] and r["original"] == r[task]
                     and {r["original"], r["proposed"]} == {0, 1} and r["reviewed_at"]
                     and datetime.fromisoformat(r["reviewed_at"]) >= datetime.fromisoformat(r["created_at"]))
        except (TypeError, ValueError, AttributeError):
            valid = False
        _check(valid,
               "Sai ID, phiên bản, nhãn hoặc thời điểm duyệt.")
        clean = _normalize(src["text"])
        if (not clean or reserved_ids.intersection((key, src["sample_id"], src["source_ref"]))
                or hashlib.sha256(clean.encode()).hexdigest() in reserved_hashes):
            continue
        # TV3 chỉ cho phép chấp nhận hoặc từ chối đúng đề xuất đã lưu.
        label = LABELS[task][r["proposed"]]
        groups[task, clean].append(dict(
            id=key, task=task, status="approved", anonymized=True, text=src["text"],
            old_label=LABELS[task][r["original"]], proposed_label=label, reviewed_label=label,
            sample_id=src["sample_id"], source_ref=src["source_ref"], message_id=r["message_id"],
            version=r["version"], reviewed_at=r["reviewed_at"]))
    # TV1 giữ dòng đầu nếu trùng cùng nhãn, cách ly toàn bộ nếu nhãn mâu thuẫn.
    return [batch[0] for batch in groups.values() if len({r["reviewed_label"] for r in batch}) == 1]


def _save(out, rows):
    _check(not out.exists(), "Thư mục lô đã tồn tại. Hãy chọn đường dẫn mới.")
    _check(not str(out).startswith("\\\\") and not any(p.lower().startswith("onedrive") for p in out.parts)
           and not any(out.is_relative_to(Path(v).resolve()) for k, v in os.environ.items()
                       if k.lower().startswith("onedrive") and v), "Phải xuất vào ổ cục bộ ngoài OneDrive.")
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = {"source": "feedback.json", "audit": "audit.csv"}
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "batch"
        folder.mkdir(mode=0o700)
        (folder / paths["source"]).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        with (folder / paths["audit"]).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "task", "decision", "reason"])
            w.writerows((r["id"], r["task"], "accept", "approved_unique") for r in rows)
        for t in LABELS:
            subset = [r for r in rows if r["task"] == t]
            if not subset:
                continue
            paths[t] = f"accepted_{t}.csv"
            with (folder / paths[t]).open("x", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["id", "task", "text", "label", "split"])
                w.writerows((r["id"], t, _normalize(r["text"]), LABELS[t].index(r["reviewed_label"]),
                             "train") for r in subset)
        folder.rename(out)
    return paths


def export_feedback(db: Path, assets: Path, tv1: Path, tv2: Path, versions: dict, out: Path) -> dict:
    """Dùng sau xác nhận quyền sử dụng. Không gọi khi chỉ kiểm tra đồng bộ."""
    try:
        db, assets, tv1, tv2, out = (Path(p).resolve() for p in (db, assets, tv1, tv2, out))
        db = db / "tv3.sqlite3" if db.is_dir() else db
        catalog = assets if assets.name == "approved.jsonl" else assets / "approved.jsonl"
        if not catalog.is_file():
            return _pending("Thiếu approved.jsonl thật đã duyệt của TV1.")
        if not db.is_file():
            return _pending("Thiếu bản SQLite D1 của TV3.")
        catalog = catalog.resolve()
        _check(catalog.name == "approved.jsonl" and not any(
            p.lower() in {"fixtures", "trials", "simulation", "tests"} for path in (catalog, db, out)
            for p in path.parts), "Không dùng đường dẫn thử nghiệm cho phản hồi thật.")
        reviews = _reviews(db)
        if not reviews:
            return _pending("Chưa có phản hồi được duyệt gắn với mẫu nguồn.")
        records = _eligible(reviews, _catalog(catalog), _inventory(tv1, tv2, versions))
        if not records:
            return _pending("Không có phản hồi hợp lệ sau đối chiếu nguồn, phiên bản, trùng và xung đột.")
        _check(not any(out.is_relative_to(p) for p in (db.parent, catalog.parent, tv1, tv2)),
               "Lưu lô mới độc lập với thư mục nguồn.")
        paths = _save(out, records)
        return {"state": "ready", "reason": "Đã xuất lô riêng cho TV1 và TV2, chưa huấn luyện.",
                "count": len(records), "paths": paths,
                "by_task": dict(Counter(r["task"] for r in records))}
    except (OSError, sqlite3.Error, UnicodeError, json.JSONDecodeError, csv.Error, KeyError,
            TypeError, AttributeError, IndexError):
        raise ValueError("Không thể đọc đúng nguồn D1/D3 hoặc ghi lô mới. Kiểm tra tệp, cấu trúc và quyền.") from None
