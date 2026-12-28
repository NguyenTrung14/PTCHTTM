"""A1, A5. Tách các tác vụ trước khi chuẩn hóa, khử trùng và phân tầng."""
from collections import Counter, defaultdict
import html
import re
import unicodedata
import numpy as np
from sklearn.model_selection import train_test_split
from .common import DATA, LABELS, SEED, SPLITS, TASKS, digest, sha, write_csv, write_json
from .load_data import load, SOURCES

# URL độc lập trong OLID và URL thật dùng chung một token. Trả dấu cuối câu về văn bản.
LINK = re.compile(r"(?<!\w)(?:(?:https?://|www\.)[^\s<>]+|url\b)", re.I)
HANDLE = re.compile(r"(?<![\w@])@[\w]+", re.UNICODE)
TAIL = ".,!?;:)]}'\"…"
VERSION = "tv1-v1"


def replace_url(match):
    token = match.group(0)
    return "url" + token[len(token.rstrip(TAIL)):]


def normalize(text):
    if not isinstance(text, str):
        raise TypeError("Tin nhắn phải là chuỗi")
    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    text = LINK.sub(replace_url, text)
    text = HANDLE.sub("@user", text)
    return " ".join(text.split())


def clean(rows, task):
    groups, removed = defaultdict(list), []
    names = LABELS[task]
    for row in rows:
        text = normalize(row["text"] or "")
        if not text or row["label"] not in names:
            reason = "empty" if not text else "invalid_label"
            removed.append(dict(row, reason=reason, kept_id=""))
            continue
        groups[text].append(dict(row, text=text, label=names.index(row["label"])))
    keep = []
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            # Không bỏ phiếu đa số. Cách ly cả nhóm, kể cả dòng đầu.
            removed.extend(dict(r, reason="conflict", kept_id="") for r in group)
        else:
            keep.append(group[0])
            removed.extend(dict(r, reason="duplicate", kept_id=group[0]["id"]) for r in group[1:])
    return keep, removed


def stratify(rows):
    def divide(items, fraction):
        return train_test_split(items, test_size=fraction, random_state=SEED,
                                stratify=[r["label"] for r in items])
    train, rest = divide(rows, 0.30)
    val, test = divide(rest, 0.50)
    return dict(zip(SPLITS, (train, val, test)))


def counts(rows):
    return {str(y): sum(r["label"] == y for r in rows) for y in (0, 1)}


def prepare(task):
    raw = list(load(task))
    if len(set(r["id"] for r in raw)) != len(raw):
        raise ValueError("Mã nguồn bị trùng")
    lengths = np.array([len((r["text"] or "").strip()) for r in raw])
    freq = Counter(r["label"] for r in raw)
    rows, removed = clean(raw, task)
    conflicts = {r["text"] for r in removed if r["reason"] == "conflict"}
    classes = LABELS[task]
    summary = {
        "source": SOURCES[task], "labels": dict(zip(classes, [0, 1])),
        "raw_n": len(raw), "raw_counts": dict(freq),
        "majority_minority": max(freq.values()) / min(freq.values()),
        "raw_positive_pct": 100 * freq[classes[1]] / len(raw),
        "missing_text": sum(not (r["text"] or "").strip() for r in raw),
        "invalid_or_missing_label": sum(r["label"] not in classes for r in raw),
        "exact_duplicate_excess": len(raw) - len(set(r["text"] for r in raw)),
        "length_min_median_p95_max": np.percentile(lengths, [0, 50, 95, 100]).tolist(),
        "length_gt500": int((lengths > 500).sum()),
        "length_le2": int((lengths <= 2).sum()),
        "no_letters_or_digits": sum(not any(c.isalnum() for c in r["text"]) for r in raw),
        "removed": {k: sum(r["reason"] == k for r in removed)
                    for k in ("empty", "invalid_label", "duplicate", "conflict")},
        "conflict_groups": len(conflicts), "clean_n": len(rows), "clean_counts": counts(rows),
        "splits": {}
    }
    write_csv(DATA / "quarantine" / f"{task}.csv", removed,
              ["id", "text", "label", "reason", "kept_id"])
    processed, index = [], []
    for part, subset in stratify(rows).items():
        path = DATA / "splits" / f"{task}_{part}.csv"
        write_csv(path, subset)
        summary["splits"][part] = {"n": len(subset), "counts": counts(subset), "sha256": digest(path)}
        for r in subset:
            processed.append(dict(r, split=part))
            index.append({"id": r["id"], "split": part, "text_sha256": sha(r["text"].encode())})
    if len(set(r["text_sha256"] for r in index)) != len(rows) or len(rows) + len(removed) != len(raw):
        raise ValueError("Không bảo toàn số mẫu hoặc còn trùng văn bản")
    write_csv(DATA / "processed" / f"{task}.csv", processed)
    write_csv(DATA / "splits" / f"{task}.csv", index)
    summary["index_sha256"] = digest(DATA / "splits" / f"{task}.csv")
    summary["processed_sha256"] = digest(DATA / "processed" / f"{task}.csv")
    return summary


def main():
    manifest = {"version": VERSION, "seed": SEED, "fractions": [0.70, 0.15, 0.15],
                "tasks": {t: prepare(t) for t in TASKS}}
    manifest["dataset_id"] = VERSION + "-" + sha(
        "".join(manifest["tasks"][t]["processed_sha256"] for t in TASKS).encode())[:12]
    write_json(DATA / "manifest.json", manifest)
    print(manifest["dataset_id"])
    for task, info in manifest["tasks"].items():
        print(task, info["raw_n"], "->", info["clean_n"], info["removed"])


if __name__ == "__main__":
    main()
