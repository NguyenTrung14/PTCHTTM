"""So khớp chuẩn hóa trên chính các ID train và validation đã đóng băng."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import sys

def module(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj

def verify_normalization(tv1: Path, tv2: Path, tv3: Path, tv4: Path):
    # TV1 và TV2 đều có gói tên src. Nạp theo đường dẫn, không trộn hai gói.
    module("_ptit_tv1", tv1/"src/__init__.py")
    from _ptit_tv1 import preprocess, load_data, common
    from app import team
    models = module("_ptit_tv2", tv2/"src/models/bundle.py")
    processing = (preprocess.normalize, models.normalize,
                  module("_ptit_tv3", tv3/"app/retrieval.py").normalize,
                  module("_ptit_tv4", tv4/"app/retrieval.py").normalize)
    counts = {}
    for task in team.IDS:
        kept = {}
        for part in ("train","validation"):
            for row in common.get_split(task, part):
                kept[row["id"]] = (part, row["text"], int(row["label"]))
        current = {"train":0, "validation":0}
        # Tệp raw là nguồn gốc chung. Chỉ xử lý những ID thuộc train và validation.
        for raw in load_data.load(task):
            if raw["id"] not in kept:
                continue
            part, expected, label = kept.pop(raw["id"])
            if (team.LABELS[task][raw["label"]] != label
                    or any(fn(raw["text"]) != expected for fn in processing)):
                raise ValueError(f"Chuẩn hóa hoặc nhãn lệch ở {task}, ID {raw['id']}.")
            current[part] += 1
        if kept:
            raise ValueError("Có ID không tìm thấy trong nguồn " + task)
        counts[task] = current
    approved = team.samples()
    if any(models.validate(text) != text for text in approved.values()):
        raise ValueError("Mã hóa lặp làm đổi dữ liệu trong C3.")
    return {"version":preprocess.VERSION,"matched":counts,"c3_unchanged":len(approved),
            "total":sum(sum(v.values()) for v in counts.values())}
