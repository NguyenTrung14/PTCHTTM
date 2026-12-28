"""D3 • Kiểm tra phản hồi đã duyệt và ẩn danh."""

import re
from collections import Counter, defaultdict

from sklearn.metrics.pairwise import cosine_similarity

from .common import DATA, LABELS, ROOT, digest, read_csv, read_json, sha, write_csv
from .preprocess import normalize

OUTPUT = ROOT / "results" / "feedback"


def save_table(name, fields, records):
    write_csv(OUTPUT / name, records, fields)


def text_hash(text):
    return sha(text.encode("utf-8"))


def reserved_hashes(task):
    """Chỉ đối chiếu mã băm. Không đọc văn bản và nhãn của tập kiểm thử."""
    path = DATA / "splits" / f"{task}.csv"
    spec = read_json(DATA / "manifest.json")["tasks"][task]
    if digest(path) != spec["index_sha256"]:
        raise ValueError(f"Sai phiên bản danh sách mẫu của {task}")
    blocked = {row["text_sha256"] for row in read_csv(path)}
    if len(blocked) != spec["clean_n"] or any(not re.fullmatch("[0-9a-f]{64}", h or "") for h in blocked):
        raise ValueError(f"Danh sách mã băm không hợp lệ cho {task}")
    return blocked


def check_record(row):
    """Nhãn duyệt do người duyệt cung cấp, không suy ra từ dự đoán."""
    task = row.get("task")
    if not isinstance(task, str) or task not in LABELS:
        return "unknown_task"
    if row.get("status") != "approved":
        return "not_approved"
    if row.get("anonymized") is not True:
        return "not_anonymized"
    text = row.get("text")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500 or not normalize(text):
        return "invalid_text"
    for field in ("old_label", "proposed_label", "reviewed_label"):
        value = row.get(field)
        if not isinstance(value, str) or value not in LABELS[task]:
            return "wrong_label"
    if row["proposed_label"] != row["reviewed_label"]:
        return "review_mismatch"
    if row["old_label"] == row["reviewed_label"]:
        return "no_change"
    return None


def audit_feedback(records, blocked):
    """Nhận danh sách phản hồi và {tác vụ: tập mã băm đã dùng}. Không sửa dữ liệu."""
    ids = [r.get("id") if isinstance(r.get("id"), str) else "" for r in records]
    counts = Counter(ids)
    audit, accepted = [], []
    groups = defaultdict(list)
    for row, item_id in zip(records, ids):
        task = row.get("task")
        entry = {"id": item_id, "task": task, "decision": "reject", "reason": ""}
        audit.append(entry)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", item_id):
            entry.update(id="", reason="invalid_id")
        elif counts[item_id] != 1:
            entry["reason"] = "duplicate_id"
        elif reason := check_record(row):
            entry["reason"] = reason
        elif not blocked.get(task):
            entry["reason"] = "missing_inventory"
        else:
            text = normalize(row["text"])
            if text_hash(text) in blocked[task]:
                entry["reason"] = "already_in_split"
            else:
                label = LABELS[task].index(row["reviewed_label"])
                groups[task, text].append((entry, label))

    # Xét trọn nhóm trước khi nhận bất kỳ bản nào để tránh nhận nhầm bản đầu.
    for (task, text), group in groups.items():
        if len({label for _, label in group}) > 1:
            for entry, _ in group:
                entry.update(decision="quarantine", reason="conflicting_labels")
            continue
        first, label = group[0]
        first.update(decision="accept", reason="approved_unique")
        accepted.append({"id": first["id"], "task": task, "text": text,
                         "label": label, "split": "train"})
        for duplicate, _ in group[1:]:
            duplicate["reason"] = "duplicate_text"
    return audit, accepted


def nearest_example(query, task, candidates, vectorizer):
    """Đáp án tham chiếu tại máy, không kết nối ChromaDB và không thay đổi nhãn."""
    eligible = [r for r in candidates if r.get("task") == task
                and r.get("status") == "approved" and r.get("anonymized") is True]
    if not eligible:
        return None, None
    matrix = vectorizer.transform([normalize(query)] + [normalize(r["text"]) for r in eligible])
    if matrix[0:1].nnz == 0:
        return None, None
    distances = 1 - cosine_similarity(matrix[0:1], matrix[1:])[0]
    ranked = [(max(0.0, float(d)), r["id"]) for i, (d, r) in
              enumerate(zip(distances, eligible)) if matrix[i + 1:i + 2].nnz]
    if not ranked:
        return None, None
    distance, sample_id = min(ranked)
    return sample_id, distance
