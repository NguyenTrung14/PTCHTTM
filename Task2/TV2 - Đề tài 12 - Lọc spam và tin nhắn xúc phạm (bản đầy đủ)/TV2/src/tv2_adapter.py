"""TV1 có thể chép riêng tệp này vào src/ của bản chấm C2, không thay các tệp khác."""
import importlib.util
import os
from pathlib import Path


def load_selected(task, model):
    root = Path(os.environ.get("TV2_ROOT", Path(__file__).resolve().parents[1])).resolve()
    if task not in ("spam", "offensive") or model not in ("svm", "rf", "bi_gru", "distilbert"):
        raise ValueError("Sai bộ lọc")
    # Tránh nhập nhầm gói 'src' trùng tên giữa hai thư mục.
    spec = importlib.util.spec_from_file_location("tv2_bundle", root / "src/models/bundle.py")
    bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundle)
    c1 = bundle.read(root / "evidence/c1_approved.json")
    block = c1["tasks"][task]
    if (c1.get("approved_by_tv2") is not True or c1.get("same_machine_confirmed") is not True
            or block["selected"] != model):
        raise ValueError("Chưa chốt phiên bản này")
    folder = root / "artifacts" / f"{task}_{model}"
    cfg = bundle.read(folder / "config.json")
    if cfg["task"] != task or cfg["model"] != model or cfg["dataset_id"] != c1["dataset_id"]:
        raise ValueError("Sai gói mô hình")
    fn, version = bundle.load_bundle(folder)
    expected = next(x["model_id"] for x in block["candidates"] if x["model"] == model)
    if version != expected:
        raise ValueError("Sai mã phiên bản")
    return fn, version
