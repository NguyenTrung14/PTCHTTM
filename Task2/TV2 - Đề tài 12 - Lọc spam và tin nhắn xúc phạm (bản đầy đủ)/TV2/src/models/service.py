"""C3/C5. Nạp một cặp MLflow cố định, trả cờ và mã mô hình theo giao diện TV1."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from .bundle import load_bundle, validate

TASKS = ("spam", "offensive")
ROOT = Path(__file__).resolve().parents[2]


class ModelUnavailable(RuntimeError):
    """TV3 ánh xạ lỗi thiếu mô hình hoặc lỗi suy luận sang HTTP 503."""


class _Filter:
    """Mỗi lần nhận một dòng, cột text chứa tin trước khi chuẩn hóa."""

    def __init__(self, folder):
        self.run, self.model_id = load_bundle(Path(folder))

    def predict(self, frame):
        if len(frame) != 1 or list(frame.columns) != ["text"]:
            raise ValueError("Cần đúng một tin ở cột text")
        result = self.run(validate(frame.iloc[0, 0]))
        if result not in (0, 1):
            raise ModelUnavailable("Nhãn không hợp lệ")
        return [int(result)]


def _load_pyfunc(path):
    """Điểm vào theo quy ước loader_module của MLflow."""
    return _Filter(path)


def predict_one(model, text):
    import pandas as pd
    return int(model.predict(pd.DataFrame({"text": [text]}))[0])


def local_client(root):
    import mlflow
    uri = (Path(root).resolve() / "registry/store").as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)


def load_registered(root, client, task, entry):
    """Kiểm tra đúng phiên bản đã khóa, kể cả sau khi chép thư mục sang máy khác."""
    import mlflow.pyfunc
    root = Path(root).resolve()
    name, version = "TV2-" + task, str(entry["version"])
    uri = f"models:/{name}/{version}"
    if uri != entry["uri"] or not version.isdecimal():
        raise ModelUnavailable("Sai địa chỉ mô hình")
    record = client.get_model_version(name, version)
    if record.status != "READY" or record.source != entry["package"]:
        raise ModelUnavailable("Hồ sơ MLflow không khớp")
    package = (root / entry["package"]).resolve()
    if not package.is_relative_to(root / "registry") or not (package / "MLmodel").is_file():
        raise ModelUnavailable("Không tìm thấy gói cục bộ")
    # Đường dẫn gói trong registry tương đối với gốc TV2.
    source = uri if Path.cwd().resolve() == root else str(package)
    model = mlflow.pyfunc.load_model(source)
    meta = model.metadata.metadata
    if (meta["task"] != task or meta["model_id"] != entry["model_id"] or meta["labels"] != entry["labels"]
            or meta["model"] != entry["model"] or model._model_impl.model_id != entry["model_id"]):
        raise ModelUnavailable("Mô hình nạp lại khác phiên bản")
    return model


class Predictor:
    """Khởi tạo một lần khi mở ứng dụng. Không tự chọn bản mới nhất."""

    def __init__(self, root=ROOT):
        self.models = {}
        self.versions = dict.fromkeys(TASKS)
        root = Path(root).resolve()
        try:
            entries = json.loads((root / "evidence/versions.json").read_text(encoding="utf-8"))["tasks"]
            if not (root / "registry/store/models").is_dir():
                return
            client = local_client(root)
        except Exception:
            return
        for task in TASKS:
            try:
                entry = entries[task]
                self.models[task] = load_registered(root, client, task, entry)
                self.versions[task] = entry["model_id"]
            except Exception:
                # Không tìm bản dự phòng, không ghi nội dung lỗi chứa dữ liệu người dùng.
                continue

    def health(self):
        ready = {task: task in self.models for task in TASKS}
        return {"ready": all(ready.values()), "filters": ready, "versions": self.versions.copy()}

    def predict(self, text):
        validate(text)  # Từ chối đầu vào sai ngay cả khi cả hai bộ lọc chưa nạp.
        if not self.health()["ready"]:
            raise ModelUnavailable("Thiếu một hoặc cả hai bộ lọc")
        result = {"message_id": str(uuid4()), "versions": self.versions.copy()}
        for task in TASKS:
            try:
                result[task] = bool(predict_one(self.models[task], text))
            except Exception:
                raise ModelUnavailable(f"Lỗi suy luận {task}") from None
        return result


def main():
    parser = argparse.ArgumentParser(description="Dự đoán cục bộ bằng hai bộ lọc C3")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--health", action="store_true")
    actions.add_argument("--text")
    args = parser.parse_args()
    engine = Predictor()
    try:
        result = engine.health() if args.health else engine.predict(args.text)
    except (ValueError, ModelUnavailable) as exc:
        print(json.dumps({"status": 422 if isinstance(exc, ValueError) else 503, "detail": str(exc)},
                         ensure_ascii=False))
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
