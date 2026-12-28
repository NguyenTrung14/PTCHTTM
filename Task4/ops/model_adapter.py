"""Kiểm tra và sao chép đúng đầu vào C3 cho app.team. Không nạp mã từ TV2."""
import json
import os
from pathlib import Path
from shutil import copyfileobj

from app import team


LOCK = Path(__file__).with_name("tv4-model-files.json")


def _inputs():
    team.configure()
    if not team.enabled() or not os.getenv("TV1_ROOT"):
        raise ValueError("Đặt TV3_GROUP đúng thư mục nhóm và dùng TV3_LOADER=app.team.")
    roots = {"tv1": Path(os.environ["TV1_ROOT"]).resolve(), "tv2": team.tv2()}
    pins = team.read_json(LOCK)
    files = {}
    for key, digest in pins.items():
        name, relative = key.split("/", 1)
        root = roots[name]
        path = (root / relative).resolve(strict=True)
        if path.relative_to(root).as_posix() != relative or not path.is_file():
            raise ValueError(f"Đường dẫn sai hoặc liên kết ngoài danh sách C3: {key}")
        if team.sha(path) != digest:
            raise ValueError(f"Sai SHA-256 nguồn: {key}. Kiểm tra lại bàn giao C1/C3.")
        files[key] = path

    # app.team chỉ dùng CSV validation cùng danh sách ID do TV2 xác nhận.
    samples = team.samples()
    tasks = {}
    for task, version in team.IDS.items():
        entry = team.entry(task)
        package = "tv2/" + entry["package"]
        bundle = package + "/data/bundle"
        cfg = team.read_json(files[bundle + "/config.json"])
        if (cfg["mode"] != "main" or cfg["model_id"] != version
                or cfg["dataset_id"] != team.DATASET or cfg["task"] != task
                or cfg["labels"] != team.LABELS[task] or cfg["model"] != entry["model"]
                or cfg["validation_sha256"] != pins[f"tv1/data/splits/{task}_validation.csv"]
                or any(pins[bundle + "/" + key] != value for key, value in cfg["files"].items())):
            raise ValueError(f"Sai gói đóng kèm phiên bản {task}.")
        tasks[task] = {
            "model_id": version, "uri": entry["uri"], "package": package,
            "weights": bundle + "/hf/model.safetensors",
            "preprocessing": package + "/code/tv2_filter/bundle.py",
            "tokenizer": bundle + "/hf/tokenizer.json",
            "tfidf": f"tv1/models/{task}_tfidf.joblib",
        }
    metadata = {"dataset_id": team.DATASET, "versions": dict(team.IDS), "tasks": tasks,
                "validation_samples": len(samples), "sha256": pins,
                "mlmodel_paths_normalized": []}
    return files, metadata


def verify() -> dict:
    """Đối chiếu tệp gốc với danh sách khóa trong mã đã duyệt, không ghi vào nguồn."""
    return _inputs()[1]


def snapshot(dest: Path) -> dict:
    """Tạo tv1, tv2 trong vùng riêng bên ngoài Git. Không ghi đè bản đã có."""
    files, metadata = _inputs()
    dest = Path(dest).resolve()
    if any(dest.is_relative_to(root) for root in
           (Path(os.environ["TV1_ROOT"]).resolve(), team.tv2())):
        raise ValueError("Không lưu bản triển khai trong nguồn TV1 hoặc TV2.")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("tv1", "tv2"):
        (dest / name).mkdir(exist_ok=False)
    for key, src in files.items():
        target = dest / key
        target.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as source, target.open("xb") as output:
            copyfileobj(source, output, 1024 * 1024)
        if team.sha(target) != metadata["sha256"][key]:
            raise ValueError(f"Tệp thay đổi trong lúc sao chép: {key}")
        if src.name == "MLmodel":
            # Các gói MLflow gốc được xuất trên Windows. Linux dùng đường dẫn POSIX.
            raw = target.read_bytes()
            old = br"    data: data\bundle"
            if raw.count(old) != 1:
                raise ValueError(f"Không nhận diện được đường dẫn gói MLflow: {key}")
            target.write_bytes(raw.replace(old, b"    data: data/bundle"))
            metadata["sha256"][key] = team.sha(target)
            metadata["mlmodel_paths_normalized"].append(key)
    return metadata


if __name__ == "__main__":
    result = verify()
    print(json.dumps({k: result[k] for k in ("dataset_id", "versions", "validation_samples")}
                     | {"verified_files": len(result["sha256"])}, indent=2))
