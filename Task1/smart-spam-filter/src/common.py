"""Đường dẫn và định dạng tệp dùng chung. Chạy từ thư mục dự án với python -m src..."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
METRICS = ROOT / "results/metrics"
FIGURES = ROOT / "results/figures"
FIXTURES = ROOT / "fixtures"
LABELS = {"spam": ("ham", "spam"), "offensive": ("NOT", "OFF")}
TASKS = tuple(LABELS)
SPLITS = ("train", "validation", "test")
SEED = 42


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_split(task, part):
    """Từ chối dùng bản dữ liệu khác với bản đã ghi trong manifest."""
    if task not in TASKS or part not in SPLITS:
        raise ValueError("Sai tác vụ hoặc tên tập")
    path = DATA / "splits" / f"{task}_{part}.csv"
    spec = read_json(DATA / "manifest.json")["tasks"][task]["splits"][part]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Sai phiên bản tập {task}/{part}")
    return read_csv(path)
