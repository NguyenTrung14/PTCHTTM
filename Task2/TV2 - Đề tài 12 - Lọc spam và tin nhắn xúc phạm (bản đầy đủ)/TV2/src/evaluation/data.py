"""A5 → B2. Chỉ dùng train, validation và chỉ mục không nhãn do TV1 bàn giao."""
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

LABELS = {"spam": {"ham": 0, "spam": 1}, "offensive": {"NOT": 0, "OFF": 1}}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_labels(rows, val):
    check([r["id"] for r in rows] == [r["id"] for r in val], "Sai mã hoặc thứ tự validation")
    check([r["true"] for r in rows] == [str(r["label"]) for r in val], "Sai nhãn validation")


def load(tv1: Path, task: str):
    """Trả về (train, validation, dataset_id) sau khi kiểm tra chỉ mục, tệp và B1."""
    check(task in LABELS, "Cần chọn spam hoặc offensive")
    tv1 = Path(tv1)
    manifest = read_json(tv1 / "data/manifest.json")
    spec, dataset = manifest["tasks"][task], manifest["dataset_id"]
    check(dataset and spec["labels"] == LABELS[task], "Thiếu phiên bản hoặc sai quy ước nhãn")
    check(manifest["seed"] == 42 and manifest["fractions"] == [0.70, 0.15, 0.15],
          "Cần đối chiếu lại seed và tỷ lệ chia tập với TV1")
    check(dataset == read_json(tv1 / "models/catalog.json")["dataset_id"], "A5 và B1 khác phiên bản")
    base = tv1 / "data/splits"
    index_path = base / f"{task}.csv"
    check(digest(index_path) == spec["index_sha256"], "Chỉ mục đã thay đổi")
    index = read_csv(index_path)
    check(len(index) == len({r["id"] for r in index}) == len({r["text_sha256"] for r in index})
          == spec["clean_n"], "Trùng hoặc thiếu mã mẫu, nội dung")
    check(Counter(r["split"] for r in index) == {k: v["n"] for k, v in spec["splits"].items()},
          "Số lượng trong chỉ mục khác manifest")
    parts = []
    for split in ("train", "validation"):
        path = base / f"{task}_{split}.csv"
        info = spec["splits"][split]
        check(digest(path) == info["sha256"], f"Sai SHA-256 của {path.name}")
        rows = read_csv(path)
        check(Counter(r["label"] for r in rows) == info["counts"], f"Sai phân bố nhãn {split}")
        ref = [r for r in index if r["split"] == split]
        for row, ix in zip(rows, ref, strict=True):
            check(row["id"] == ix["id"] and row["id"] and row["text"].strip()
                  and sha256(row["text"].encode()).hexdigest() == ix["text_sha256"]
                  and row["label"] in ("0", "1"), f"Sai ID, nội dung hoặc nhãn trong {split}")
            row["label"] = int(row["label"])
        parts.append(rows)
    train, val = parts
    for algo in ("svm", "rf"):
        verify_labels(read_csv(tv1 / f"results/metrics/{task}_{algo}_validation.csv"), val)
    return train, val, dataset
