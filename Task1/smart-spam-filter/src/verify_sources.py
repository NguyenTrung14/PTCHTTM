"""Đối chiếu độc lập tệp gốc → ID → nhãn → điểm xác thực. Không ghi nội dung tin."""

import csv
from collections import Counter, defaultdict
from io import TextIOWrapper
from math import isclose
from statistics import median, quantiles
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import (DATA, FIXTURES, LABELS, METRICS, MODELS, SPLITS, TASKS, digest,
                     get_split, read_csv, read_json, sha, write_csv, write_json)
from .load_data import SOURCES
from .preprocess import normalize
from .train import FEATURES


def check(ok, detail):
    if not ok:
        raise ValueError(f"Không khớp khi đối chiếu {detail}")


def originals(task, path):
    """Đọc thẳng từng dòng SMS hoặc từng ID OLID, độc lập với trình nạp dữ liệu."""
    if task == "spam":
        with ZipFile(path) as archive, archive.open("SMSSpamCollection") as raw:
            for n, line in enumerate(TextIOWrapper(raw, encoding="utf-8-sig"), 1):
                label, text = line.rstrip("\r\n").split("\t", 1)
                yield f"sms-{n:05d}", text, label
    else:
        with path.open(encoding="utf-8-sig", newline="") as raw:
            for row in csv.reader(raw, delimiter="\t", quoting=csv.QUOTE_NONE):
                if row[0] != "id":
                    yield "olid-" + row[0], row[1], row[2]


def fixture_hashes():
    """Chỉ lấy dấu vết để loại trừ trùng lặp. Không đưa mẫu minh họa vào mô hình."""
    hashes = set()
    for name in ("feedback", "observations", "messages", "chroma_cases"):
        records = read_json(FIXTURES / f"{name}.json")
        if name == "chroma_cases":
            records = records["corpus"] + records["cases"]
        for row in records:
            hashes.add(sha(normalize(row.get("text") or row["query"]).encode()))
    return hashes


def trace(task, spec, excluded):
    labels = {"ham": 0, "spam": 1} if task == "spam" else {"NOT": 0, "OFF": 1}
    path = DATA / "raw" / SOURCES[task]["file"]
    check(digest(path) == SOURCES[task]["sha256"] == spec["source"]["sha256"], path.name)
    raw = list(originals(task, path))
    counts = Counter(label for _, _, label in raw)
    check(counts == spec["raw_counts"] and labels == spec["labels"], task + " nhãn gốc")
    check(len(raw) == spec["raw_n"] == len({i for i, _, _ in raw}), task + " ID nguồn")

    groups = defaultdict(list)
    for sample_id, text, label in raw:
        groups[normalize(text)].append((sample_id, str(labels[label])))
    # Lưu bản đầu khi cả nhóm thống nhất nhãn. Cách ly cả nhóm mâu thuẫn.
    kept, removed = {}, {}
    for text, group in groups.items():
        conflict = len({y for _, y in group}) > 1
        for i, (sample_id, y) in enumerate(group):
            if conflict or i:
                removed[sample_id] = (text, y, "conflict" if conflict else "duplicate")
            else:
                kept[sample_id] = (text, y)
    quarantined = read_csv(DATA / "quarantine" / f"{task}.csv")
    check(len(quarantined) == len(removed) and
          all(removed.pop(r["id"], None) == (r["text"], r["label"], r["reason"])
              for r in quarantined), task + " dòng loại")
    check(not excluded.intersection(sha(t.encode()) for t in groups), task + " mẫu minh họa")
    processed, index, parts, details = [], [], {}, {}
    for split in SPLITS:
        # Chỉ kiểm tra nguồn gốc và cơ cấu lớp của test, không tính dự đoán.
        rows = get_split(task, split)
        expected = spec["splits"][split]
        check(len(rows) == expected["n"] and Counter(r["label"] for r in rows)
              == expected["counts"], task + " " + split)
        for r in rows:
            check(kept.pop(r["id"], None) == (r["text"], r["label"]), task + " " + r["id"])
            index.append(dict(id=r["id"], split=split, text_sha256=sha(r["text"].encode())))
            processed.append(dict(r, split=split))
        details[split] = dict(matched_rows=len(rows), counts=expected["counts"],
                              sha256=expected["sha256"])
        if split != "test":
            parts[split] = rows
    check(not kept and len(processed) == spec["clean_n"] and
          Counter(r["label"] for r in processed) == spec["clean_counts"], task + " tổng sau lọc")
    for folder, expected, key in (("processed", processed, "processed"), ("splits", index, "index")):
        file = DATA / folder / f"{task}.csv"
        check(read_csv(file) == expected and digest(file) == spec[key + "_sha256"], file.name)
    info = dict(source=path.name, raw_sha256=digest(path), raw_counts=counts,
                id_reference="SMSSpamCollection line (1-based)" if task == "spam" else "OLID id",
                raw_rows=len(raw), removed_rows=len(quarantined), verified_rows=len(processed),
                clean_counts=spec["clean_counts"], splits=details, fixture_text_matches=0)
    return info, parts


def metrics(truth, pred):
    """Tính trực tiếp từ bốn ô đếm, độc lập với src.evaluate."""
    freq = Counter(zip(truth, pred))
    tn, fp, fn, tp = (freq[y, p] for y in (0, 1) for p in (0, 1))
    f1_pos = 2 * tp / max(1, 2 * tp + fp + fn)
    f1_neg = 2 * tn / max(1, 2 * tn + fp + fn)
    return dict(n=len(pred), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / len(pred),
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=f1_pos, macro_f1=(f1_pos + f1_neg) / 2)


def verify_validation(task, spec, parts, reports):
    file = MODELS / f"{task}_tfidf.joblib"
    check(digest(file) == spec["tfidf_sha256"], file.name)
    vectorizer = joblib.load(file)
    rebuilt = TfidfVectorizer(**FEATURES, dtype=np.float32).fit(r["text"] for r in parts["train"])
    check(vectorizer.vocabulary_ == rebuilt.vocabulary_ and
          np.array_equal(vectorizer.idf_, rebuilt.idf_), task + " TF-IDF train")
    val = parts["validation"]
    matrix = rebuilt.transform(r["text"] for r in val)
    check((matrix != vectorizer.transform(r["text"] for r in val)).nnz == 0, task + " vector")
    truth = [int(r["label"]) for r in val]
    check(reports == read_csv(METRICS / f"{task}_validation.csv") and
          sorted(r["model"] for r in reports) == ["rf", "svm"], task + " bảng xác thực")
    result = {}
    for row in reports:
        name = row["model"]
        model_file = MODELS / f"{task}_{name}.joblib"
        meta = spec["models"][name]
        check(digest(model_file) == meta["sha256"] and row["model_id"] == meta["version"],
              model_file.name)
        predicted = joblib.load(model_file).predict(matrix).tolist()
        logged = read_csv(METRICS / f"{task}_{name}_validation.csv")
        check(len(logged) == len(val) == len(predicted), name + " số dự đoán")
        for r, y, p, log in zip(val, truth, predicted, logged):
            kind = "" if y == p else ("FP" if p == 1 else "FN")
            check((r["id"], y, p, kind) == (log["id"], int(log["true"]), int(log["pred"]),
                  log["error"]), name + " " + r["id"])
        figures = metrics(truth, predicted)
        figures["p95_ms"] = quantiles([float(r["latency_ms"]) for r in logged],
                                      n=100, method="inclusive")[94]
        check(all(isclose(float(row[k]), v, abs_tol=1e-12, rel_tol=0) for k, v in figures.items()),
              name + " chỉ số")
        result[name] = dict(model_id=meta["version"], matched_predictions=len(val), **figures)
    return dict(train_tfidf_match=True, vocabulary_size=matrix.shape[1], models=result)


def paired_counts(task, validation):
    """Tái tính bảng hai mô hình cùng đúng, cùng sai hoặc bất đồng."""
    predictions = [{r["id"]: int(r["pred"]) for r in read_csv(
        METRICS / f"{task}_{name}_validation.csv")} for name in ("svm", "rf")]
    for y, label in enumerate(LABELS[task]):
        rows = [r for r in validation if int(r["label"]) == y]
        counts = Counter(tuple(model[r["id"]] == y for model in predictions) for r in rows)
        def length(correct):
            values = [len(r["text"]) for r in rows if (predictions[0][r["id"]] == y) == correct]
            return median(values) if values else None
        yield dict(task=task, label=label, both_correct=counts[True, True],
                   only_svm_correct=counts[True, False], only_rf_correct=counts[False, True],
                   both_wrong=counts[False, False], n=len(rows),
                   median_chars_svm_correct=length(True), median_chars_svm_wrong=length(False))


def verify_onnx():
    """Đối chiếu danh sách C6, nhãn dự đoán và độ trễ với các tệp bằng chứng."""
    from .benchmark import uci_cases
    from .predict import load_pair
    bench = read_json(METRICS / "benchmark.json")
    source = bench["source"]
    check(source["raw_sha256"] == SOURCES["spam"]["sha256"] and source["split"] == "validation"
          and source["split_sha256"] == digest(DATA / "splits/spam_validation.csv")
          and source["cases_sha256"] == digest(METRICS / "onnx_cases.csv"), "nguồn đo ONNX")
    records = read_csv(METRICS / "onnx_cases.csv")
    expected = uci_cases()
    predictors = {key: load_pair("spam", name)[0] for key, name in
                  (("sklearn", "rf"), ("onnx", "onnx"))}
    for r, entry in zip(records, expected, strict=True):
        check((r["id"], r["true"], r["text_sha256"], r["split"]) ==
              (entry["id"], entry["label"], sha(entry["text"].encode()), "validation"),
              "nguồn C6 " + entry["id"])
        for name, predict in predictors.items():
            check(predict(entry["text"]) == int(r[name]), name + " " + r["id"])
    matched = sum(r["sklearn"] == r["onnx"] for r in records)
    check(matched == bench["matched"] and len(records) == bench["total"], "số nhãn khớp")
    timings = read_csv(METRICS / "onnx_times_ms.csv")
    check(Counter(r["id"] for r in timings) == {r["id"]: bench["rounds"] for r in records}
          and len(timings) == bench["per_engine"], "số lần đo theo từng ID")
    out = dict(source=source, matched=matched, n=len(records))
    for name in predictors:
        ms = [float(r[name]) for r in timings]
        p95 = quantiles(ms, n=100, method="inclusive")[94]
        check(isclose(p95, bench[name]["p95_ms"], abs_tol=1e-10)
              and isclose(median(ms), bench[name]["p50_ms"], abs_tol=1e-10), "độ trễ " + name)
        errors = [r["id"] for r in records if r["true"] != r[name]]
        out[name] = dict(correct=len(records) - len(errors), error_ids=errors, p95_ms=p95)
    return out


def main():
    manifest = read_json(DATA / "manifest.json")
    catalog = read_json(MODELS / "catalog.json")
    reports = read_csv(METRICS / "validation.csv")
    dataset = manifest["dataset_id"]
    check(catalog["dataset_id"] == dataset and len(reports) == 4 and
          all(r["dataset_id"] == dataset for r in reports), "phiên bản")
    excluded = fixture_hashes()
    report = dict(dataset_id=dataset, model_scoring_splits=["validation"], test_predictions=0,
                  p95_source="saved per-row validation timings", tasks={})
    paired = []
    for task in TASKS:
        info, parts = trace(task, manifest["tasks"][task], excluded)
        subset = [r for r in reports if r["task"] == task]
        info["validation"] = verify_validation(task, catalog["tasks"][task], parts, subset)
        paired.extend(paired_counts(task, parts["validation"]))
        report["tasks"][task] = info
        print(task, info["verified_rows"], "source rows matched;", len(parts["validation"]),
              "validation predictions matched per model")
    report["onnx"] = verify_onnx()
    write_csv(METRICS / "paired_validation.csv", paired)
    write_json(METRICS / "source_audit.json", report)
    print("UCI validation, RF / ONNX:", report["onnx"]["matched"], "/", report["onnx"]["n"])
