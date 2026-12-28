"""B1. Mỗi tác vụ học một TF-IDF duy nhất. Chỉ đọc train và validation."""
import os
import platform
from importlib.metadata import version
from time import perf_counter
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from . import train_svm, train_rf
from .common import (DATA, METRICS, MODELS, TASKS, digest, get_split, read_json,
                     write_csv, write_json)
from .evaluate import choose, latency, scores

# Giữ từ ngắn, phủ định, @user, dấu câu, ký hiệu tiền và emoji.
TOKEN = r"(?u)@user\b|\w+(?:['’]\w+)*|[^\w\s]"
FEATURES = dict(ngram_range=(1, 2), token_pattern=TOKEN, lowercase=False, min_df=2,
                sublinear_tf=True, max_features=30000, norm="l2", smooth_idf=True)


def machine():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"cpu": cpu, "os": platform.platform(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count(), "libraries": {p: version(p) for p in [
                "numpy", "scipy", "scikit-learn", "joblib", "skl2onnx", "onnx",
                "onnxruntime", "matplotlib", "threadpoolctl"]}}


def fit_task(task, data_id):
    train, val = get_split(task, "train"), get_split(task, "validation")
    y = np.array([int(r["label"]) for r in train])
    texts = [r["text"] for r in val]
    truth = [int(r["label"]) for r in val]
    vectorizer = TfidfVectorizer(**FEATURES, dtype=np.float32)
    started = perf_counter()
    train_x = vectorizer.fit_transform(r["text"] for r in train)
    fit_s = perf_counter() - started
    val_x = vectorizer.transform(texts)
    tf_path = MODELS / f"{task}_tfidf.joblib"
    joblib.dump(vectorizer, tf_path, compress=3)
    records, specs = [], {}
    for name, builder in (("svm", train_svm), ("rf", train_rf)):
        model = builder.build()
        config = model.get_params()
        started = perf_counter()
        model.fit(train_x, y)
        clf_s = perf_counter() - started
        if name == "rf":
            model.n_jobs = 1
        path = MODELS / f"{task}_{name}.joblib"
        joblib.dump(model, path, compress=3)
        model = joblib.load(path)
        predictions = model.predict(val_x)
        # Cùng phạm vi so sánh với TV2, gồm mã hóa từng văn bản chuẩn hóa.
        p95, times = latency(lambda t: model.predict(vectorizer.transform([t])), texts)
        metrics = scores(truth, predictions)
        rows = []
        for r, y_true, y_pred, ms in zip(val, truth, predictions, times):
            error = "" if y_true == y_pred else ("FP" if y_pred == 1 else "FN")
            rows.append(dict(id=r["id"], true=y_true, pred=int(y_pred), error=error,
                             latency_ms=ms))
        write_csv(METRICS / f"{task}_{name}_validation.csv", rows)
        model_id = f"{name}-{digest(path)[:10]}-{digest(tf_path)[:8]}"
        records.append(dict(task=task, model=name, dataset_id=data_id, model_id=model_id,
                            **metrics, p95_ms=p95, tfidf_s=fit_s, classifier_s=clf_s,
                            train_s=fit_s + clf_s, classifier_bytes=path.stat().st_size,
                            tfidf_bytes=tf_path.stat().st_size, n_features=train_x.shape[1]))
        specs[name] = dict(version=model_id, train_params=config, sha256=digest(path))
        print(task, name, metrics, "p95_ms", p95, flush=True)
    write_csv(METRICS / f"{task}_validation.csv", records)
    return records, dict(models=specs, tfidf_sha256=digest(tf_path),
                         n_features=train_x.shape[1], provisional=choose(records)["model"])


def main():
    MODELS.mkdir(exist_ok=True)
    dataset = read_json(DATA / "manifest.json")["dataset_id"]
    catalog = dict(dataset_id=dataset, environment=machine(), tfidf=dict(FEATURES, dtype="float32"),
                   latency=dict(input="normalized text", batch=1, warmup=30,
                                samples="all validation rows in file order", threads=1), tasks={})
    all_rows = []
    with threadpool_limits(limits=1):
        for task in TASKS:
            rows, spec = fit_task(task, dataset)
            all_rows.extend(rows)
            catalog["tasks"][task] = spec
    write_csv(METRICS / "validation.csv", all_rows)
    write_json(MODELS / "catalog.json", catalog)


if __name__ == "__main__":
    main()
