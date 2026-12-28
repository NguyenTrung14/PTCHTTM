"""Hai bộ lọc độc lập. Chỉ nhận mô hình thật từ TV2."""
import importlib
import json
import os
from pathlib import Path
from typing import Protocol

from app.sources import TASKS


class Filter(Protocol):
    version: str

    def predict(self, text: str) -> bool: ...


class PipelineFilter:
    """Dùng khi TV2 giao trọn pipeline sklearn, gồm cả tiền xử lý."""

    def __init__(self, task: str, assets: Path):
        import joblib
        entry = json.loads((assets / "models.json").read_text(encoding="utf-8-sig"))[task]
        path = (assets / entry["file"]).resolve()
        if not path.is_relative_to(assets.resolve()) or path.suffix != ".joblib":
            raise ValueError("Tệp ngoài thư mục mô hình.")
        self.version = entry["version"]
        self.labels = (entry["negative"], entry["positive"])
        if not all(type(x) in (int, str, bool) for x in self.labels) or self.labels[0] == self.labels[1]:
            raise ValueError("Ánh xạ nhãn không hợp lệ.")
        self.pipeline = joblib.load(path)
        if not callable(getattr(self.pipeline, "predict", None)) or set(self.pipeline.classes_) != set(self.labels):
            raise ValueError("Nhãn mô hình và cấu hình không khớp.")

    def predict(self, text: str) -> bool:
        values = self.pipeline.predict([text])
        if len(values) != 1 or values[0] not in self.labels:
            raise ValueError("Không nhận diện được nhãn.")
        return bool(values[0] == self.labels[1])


def load_filter(task: str, assets: Path, loader: str | None = None) -> Filter:
    if task not in TASKS:
        raise ValueError("Tác vụ không hợp lệ.")
    name = os.getenv("TV3_LOADER", "") if loader is None else loader
    model = (importlib.import_module(name).load_filter(task, assets)
             if name else PipelineFilter(task, assets))
    if (not isinstance(model.version, str) or not 1 <= len(model.version) <= 128
            or model.version.strip() != model.version or not model.version.isprintable()
            or not callable(model.predict)):
        raise ValueError("Thiếu phiên bản thật hoặc hàm dự đoán.")
    return model


class Filters:
    def __init__(self, assets: Path, loader: str | None = None):
        self.models = {}
        self.failed = set()
        self.errors = {}
        for task in TASKS:
            try:
                self.models[task] = load_filter(task, assets, loader)
            except Exception as exc:
                # Chỉ lưu loại lỗi, không ghi dữ liệu của mô hình hoặc nội dung tin.
                self.errors[task] = type(exc).__name__

    def health(self) -> dict:
        status = {}
        for task in TASKS:
            model = self.models.get(task)
            status[task] = dict(ready=model is not None and task not in self.failed,
                                version=model.version if model is not None else None)
        status["ready"] = all(status[t]["ready"] for t in TASKS)
        return status

    def predict(self, text: str) -> dict:
        if not self.health()["ready"]:
            raise RuntimeError("Chưa sẵn sàng.")
        result = {}
        for task in TASKS:
            model = self.models[task]
            try:
                flag = model.predict(text)
                if type(flag) is not bool:
                    raise TypeError("Bộ nạp phải trả bool.")
                result[task] = flag
                result[task + "_version"] = model.version
            except Exception as exc:
                self.failed.add(task)
                self.errors[task] = type(exc).__name__
                raise RuntimeError("Cần kiểm tra lại mô hình.") from None
        return result
