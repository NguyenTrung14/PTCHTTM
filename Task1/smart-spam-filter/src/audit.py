"""B6. Tái tính từ dữ liệu đã lưu, xác minh ID, TF-IDF, ma trận và điểm số."""
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import (DATA, METRICS, MODELS, SPLITS, TASKS, digest, get_split, read_csv,
                     read_json, sha, write_csv, write_json)
from .evaluate import choose, percentile95, scores
from .load_data import load
from .preprocess import clean, counts, stratify
from .train import FEATURES


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_task(task, spec, catalog, metrics):
    kept, removed = clean(list(load(task)), task)
    expected = stratify(kept)
    path = DATA / "splits" / f"{task}.csv"
    require(digest(path) == spec["index_sha256"], "Sai danh sách ID")
    ids, hashes, index = set(), set(), []
    split_counts = {}
    for part in SPLITS:
        # Đối chiếu dữ liệu A5 bằng mã và thống kê. Không dự đoán trên test.
        rows = get_split(task, part)
        rows = [dict(r, label=int(r["label"])) for r in rows]
        require(rows == expected[part], f"Chia lại không khớp {task}/{part}")
        split_counts[part] = counts(rows)
        require(split_counts[part] == spec["splits"][part]["counts"], "Sai tần suất nhãn")
        for r in rows:
            key = sha(r["text"].encode())
            require(key not in hashes and r["id"] not in ids, "Trùng ID hoặc nội dung")
            ids.add(r["id"])
            hashes.add(key)
            index.append(dict(id=r["id"], split=part, text_sha256=key))
    require(index == read_csv(path), "Sai ánh xạ ID")
    require(len(ids) == spec["clean_n"] == len(kept), "Sai số mẫu sau lọc")
    require(len(removed) + len(ids) == spec["raw_n"], "Sai tổng mẫu nguồn")
    require(digest(DATA / "processed" / f"{task}.csv") == spec["processed_sha256"],
            "Sai dữ liệu đã xử lý")
    tf = joblib.load(MODELS / f"{task}_tfidf.joblib")
    require(digest(MODELS / f"{task}_tfidf.joblib") == catalog["tfidf_sha256"], "Sai vectorizer")
    ref = TfidfVectorizer(**FEATURES, dtype=np.float32).fit(r["text"] for r in expected["train"])
    require(tf.vocabulary_ == ref.vocabulary_ and np.array_equal(tf.idf_, ref.idf_),
            "Từ vựng hoặc IDF khác bản chỉ học train")
    val = expected["validation"]
    x = tf.transform(r["text"] for r in val)
    truth = [r["label"] for r in val]
    subset = [r for r in metrics if r["task"] == task]
    require(len(subset) == 2 and {r["model"] for r in subset} == {"svm", "rf"}, "Thiếu kết quả")
    for report in subset:
        name = report["model"]
        model_path = MODELS / f"{task}_{name}.joblib"
        require(digest(model_path) == catalog["models"][name]["sha256"], "Sai mô hình")
        out = joblib.load(model_path).predict(x)
        logged = read_csv(METRICS / f"{task}_{name}_validation.csv")
        require([r["id"] for r in logged] == [r["id"] for r in val], "Sai ID xác thực")
        require([int(r["true"]) for r in logged] == truth, "Sai nhãn tham chiếu")
        require([int(r["pred"]) for r in logged] == list(out), "Sai nhãn dự đoán")
        verify = scores(truth, out)
        verify["p95_ms"] = percentile95([float(r["latency_ms"]) for r in logged])
        for k, v in verify.items():
            require(abs(float(report[k]) - v) < 1e-10, f"Sai {name}/{k}")
    require(catalog["provisional"] == choose(subset)["model"], "Sai xếp hạng")
    return dict(counts=split_counts, unique_ids=len(ids), unique_texts=len(hashes),
                regenerated_split_matches=True, train_only_vocabulary_and_idf_match=True,
                validation_predictions_and_metrics_match=True, provisional=choose(subset)["model"])


def main():
    manifest = read_json(DATA / "manifest.json")
    catalog = read_json(MODELS / "catalog.json")
    metrics = read_csv(METRICS / "validation.csv")
    require(catalog["dataset_id"] == manifest["dataset_id"] and len(metrics) == 4, "Sai phiên bản")
    result = {"dataset_id": manifest["dataset_id"], "model_scoring_splits": ["validation"],
              "test_used_for_selection": False, "tasks": {}}
    distribution = []
    for task in TASKS:
        info = check_task(task, manifest["tasks"][task], catalog["tasks"][task], metrics)
        result["tasks"][task] = info
        for part, freq in info["counts"].items():
            n = sum(freq.values())
            distribution.append(dict(task=task, split=part, n=n, negative=freq["0"], positive=freq["1"],
                                     positive_pct=100 * freq["1"] / n, split_pct=100 * n / info["unique_ids"]))
    write_csv(METRICS / "distribution.csv", distribution)
    write_json(METRICS / "audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
