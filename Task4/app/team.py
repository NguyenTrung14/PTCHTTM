"""Đọc đúng gói PTCHTTM. Không sửa Task1, Task2 hay mở tập test."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from app.sources import TASKS, clean

DATASET = "tv1-v1-a70fe08e085c"
IDS = {"spam": "distilbert-e6c246ac08f6b096", "offensive": "distilbert-ff92d9d176627fed"}
LABELS = {"spam": {"ham": 0, "spam": 1}, "offensive": {"NOT": 0, "OFF": 1}}
# Các mã trong chính danh sách C3, cờ dự kiến đã quan sát bằng trọng số gốc.
CASES = {"no_flags": "sms-00820", "spam_only": "sms-03392",
         "offensive_only": "sms-05545", "both": "olid-17779"}


def configure():
    """Dùng thư mục đã chỉ định hoặc đặt Task3 ngang hàng Task1 và Task2."""
    parent = Path(__file__).resolve().parents[2]
    group = os.getenv("TV3_GROUP")
    if group or (parent / "Task1/smart-spam-filter").is_dir() and (parent / "Task2").is_dir():
        root = Path(group).resolve() if group else parent
        os.environ.setdefault("TV1_ROOT", str(root / "Task1/smart-spam-filter"))
        if not os.getenv("TV2_ROOT"):
            choices = [f.parent.parent for f in (root/"Task2").glob("**/evidence/versions.json")
                       if f.parent.parent.name == "TV2" and (f.parent.parent/"registry").is_dir()]
            if len(choices) == 1:
                os.environ["TV2_ROOT"] = str(choices[0])
        os.environ.setdefault("TV3_LOADER", "app.team")
    if os.getenv("TV1_ROOT"):
        os.environ.setdefault("TV3_UCI", str(Path(os.environ["TV1_ROOT"])/"data/raw/sms.zip"))
    if os.getenv("TV2_ROOT"):
        os.environ.setdefault("TV3_LOADER", "app.team")
    if enabled():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        sys.dont_write_bytecode = True


def enabled():
    return os.getenv("TV3_LOADER") == "app.team"


def require(ok, note):
    if not ok:
        raise ValueError(note)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tv2():
    if not os.getenv("TV2_ROOT"):
        raise FileNotFoundError("Cần chỉ rõ TV2_ROOT.")
    return Path(os.environ["TV2_ROOT"]).resolve()


def entry(task):
    folder = tv2() / "evidence"
    current = read_json(folder/"versions.json")
    c1 = read_json(folder/"c1_approved.json")
    item = current["tasks"][task]
    choice = c1["tasks"][task]
    require(current["dataset_id"] == c1["dataset_id"] == DATASET and c1["approved_by_tv2"] is True
            and current["c1_sha256"] == sha(folder/"c1_approved.json"), "Không khớp quyết định C1.")
    require(item["model"] == choice["selected"] == "distilbert"
            and item["model_id"] == IDS[task] and item["labels"] == LABELS[task]
            and item["uri"] == f"models:/TV2-{task}/1" and str(item["version"]) == "1"
            and any(r["model"] == item["model"] and r["model_id"] == IDS[task]
                    for r in choice["candidates"]), "Gói khác cặp phiên bản TV2 đã chốt.")
    return item


def modules():
    root = tv2()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.models import bundle, service
    for mod in (bundle, service):
        require(Path(mod.__file__).resolve().parent == root/"src/models", "Trùng mô-đun src.")
    return bundle, service


class TV2Filter:
    def __init__(self, task, direct=False):
        self.version = entry(task)["model_id"]
        root = tv2()
        bundle, service = modules()
        self.validator = bundle.validate
        self.direct = direct
        if direct:
            self.engine, version = bundle.load_bundle(root/"artifacts"/f"{task}_distilbert")
            require(version == self.version, "Trọng số gốc khác bản đăng ký.")
        else:
            # MLflow khởi tạo .trash trong kho siêu dữ liệu. Dùng bản tạm để bảo toàn TV2.
            with TemporaryDirectory() as tmp:
                shutil.copytree(root/"registry/store", Path(tmp)/"registry/store")
                client = service.local_client(Path(tmp))
                self.engine = service.load_registered(root, client, task, entry(task))
            self.infer = service.predict_one

    def predict(self, text):
        if self.direct:
            flag = self.engine(self.validator(text))
        else:
            flag = self.infer(self.engine, text)
        require(flag in (0, 1), "Nhãn ngoài ánh xạ TV2.")
        return bool(flag)


def load_filter(task, assets):
    return TV2Filter(task)


def source(task, split="validation"):
    require(task in TASKS and split in ("validation", "train"), "Chỉ đọc train hoặc validation.")
    root = Path(os.environ["TV1_ROOT"])
    manifest = read_json(root/"data/manifest.json")
    refs = read_json(tv2()/"evidence/report_sources.json")
    path = root/"data/splits"/f"{task}_{split}.csv"
    require(refs["dataset_id"] == manifest["dataset_id"] == DATASET
            and refs["split"] == "validation"
            and sha(path) == refs["tasks"][task][split+"_sha256"]
            == manifest["tasks"][task]["splits"][split]["sha256"], "Sai nguồn hoặc mã băm.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def samples() -> dict[str, str]:
    folder = tv2()/"evidence"
    refs = read_json(folder/"report_sources.json")
    reload_path = folder/"reload_validation.csv"
    require(sha(reload_path) == refs["reload_sha256"], "Sai mã băm bộ 20 tin.")
    with reload_path.open(encoding="utf-8-sig", newline="") as f:
        evidence = list(csv.DictReader(f))
    result = {}
    for task in TASKS:
        info = entry(task)
        rows = source(task)
        subset = [r for r in evidence if r["task"] == task]
        keys = [r["id"] for r in subset]
        require(len(keys) == len(set(keys)) == 10 and keys == refs["tasks"][task]["chosen_ids"],
                "Thứ tự 10 mã mỗi tác vụ không khớp C3.")
        for record in subset:
            key = record["id"]
            row = rows[key]
            require(record["true"] == row["label"] and record["model_id"] == info["model_id"]
                    and record["uri"] == info["uri"], "Hồ sơ C3 lệch nguồn.")
            result[key] = clean(row["text"])
    require(len(evidence) == len(result) == len(set(result.values())) == 20, "Cần 20 tin phân biệt.")
    return result


def boundary500():
    text = source("offensive", "train")["olid-92513"]["text"]
    require(len(text.strip()) == 500, "Độ dài tin OLID đã thay đổi.")
    return text
