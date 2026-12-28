"""C3. Kiểm tra lựa chọn C1 và đóng gói từng mô hình bằng MLflow."""
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4


def winner(block):
    rows = block["candidates"]
    if len(rows) != 4 or {r["model"] for r in rows} != {"svm", "rf", "bi_gru", "distilbert"}:
        raise ValueError("C1 chưa đủ bốn mô hình")
    for candidate in rows:
        f1, p95 = float(candidate["macro_f1"]), float(candidate["p95_ms"])
        if not candidate["model_id"] or not (0 <= f1 <= 1 and isfinite(p95) and p95 > 0):
            raise ValueError("Thiếu mã hoặc sai số liệu C1")
    row = min(rows, key=lambda r: (-float(r["macro_f1"]), float(r["p95_ms"])))
    if row["model"] != block["selected"] or not row["model_id"]:
        raise ValueError("Lựa chọn C1 không khớp bảng điểm")
    return row


def save_package(path, folder, config):
    import mlflow.pyfunc
    libraries = ["mlflow-skinny", "numpy", "pandas", "pyarrow"]
    if config["model"] in ("svm", "rf"):
        libraries += ["scipy", "scikit-learn", "joblib"]
    else:
        libraries += ["torch", "safetensors"]
        if config["model"] == "distilbert":
            libraries += ["transformers", "tokenizers"]
    with TemporaryDirectory(dir=path.parent) as tmp:
        code, data = Path(tmp) / "tv2_filter", Path(tmp) / "bundle"
        code.mkdir()
        (code / "__init__.py").touch()
        for name in ("service.py", "bundle.py"):
            copyfile(Path(__file__).with_name(name), code / name)
        # Chỉ đóng gói các tệp dùng cho suy luận, không đưa nhật ký hay CSV vào MLflow.
        for key in ["config.json", *config["files"]]:
            dst = data / key
            dst.parent.mkdir(exist_ok=True, parents=True)
            copyfile(folder / key, dst)
        mlflow.pyfunc.save_model(
            path=str(path), loader_module="tv2_filter.service", data_path=str(data),
            code_paths=[str(code)],
            metadata={k: config[k] for k in ("task", "model", "model_id", "labels")},
            pip_requirements=[f"{p}=={version(p).split('+')[0]}" for p in libraries],
        )


def register_one(client, root, task, folder, config, row, dataset):
    path = root / "registry/packages" / f"{task}-{uuid4().hex[:10]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_package(path, folder, config)
    source = path.relative_to(root).as_posix()
    name = "TV2-" + task
    if name not in {r.name for r in client.search_registered_models()}:
        client.create_registered_model(name)
    tags = dict(dataset_id=dataset, model_id=row["model_id"], model=row["model"],
                validation_macro_f1=str(row["macro_f1"]), p95_ms=str(row["p95_ms"]))
    record = client.create_model_version(name, source, tags=tags)
    return dict(model=row["model"], model_id=row["model_id"], version=str(record.version),
                uri=f"models:/{name}/{record.version}", package=source, labels=config["labels"])
