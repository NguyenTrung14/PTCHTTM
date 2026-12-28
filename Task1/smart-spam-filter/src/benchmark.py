"""C6. Đối chiếu RF với ONNX trên 20 SMS thuộc tập xác thực của UCI."""
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .common import (DATA, LABELS, METRICS, MODELS, digest, get_split, read_json,
                     sha, write_csv, write_json)
from .evaluate import percentile95, timed_ms
from .export_onnx import PATH, cpu_session
from .load_data import load, SOURCES
from .preprocess import normalize
from .train import machine

WARMUPS, ROUNDS = 3, 30


def uci_cases():
    """Lấy trước khi dự đoán theo thứ tự đã đóng băng, xen kẽ ham và spam."""
    validation = get_split("spam", "validation")
    groups = [[dict(r, validation_position=i) for i, r in enumerate(validation, 1)
               if r["label"] == label][:10] for label in ("0", "1")]
    selected = [r for pair in zip(*groups) for r in pair]
    if len(selected) != 20 or len({r["id"] for r in selected}) != 20 or len(
            {r["text"] for r in selected}) != 20:
        raise ValueError("Cần 10 ham và 10 spam riêng biệt từ UCI validation")
    # Tìm lại từng dòng trong bản ZIP đã xác minh SHA-256. Không dùng tin mẫu UI.
    raw = {r["id"]: r for r in load("spam")}
    for item in selected:
        original = raw[item["id"]]
        if (normalize(original["text"]) != item["text"] or
                LABELS["spam"][int(item["label"])] != original["label"]):
            raise ValueError(f"Sai nội dung hoặc nhãn so với UCI, mã {item['id']}")
    return selected


def run():
    meta = read_json(MODELS / "onnx.json")
    if any(digest(p) != meta[k] for p, k in [
            (PATH, "sha256"), (MODELS / "spam_rf.joblib", "source_sha256"),
            (MODELS / "spam_tfidf.joblib", "tfidf_sha256")]):
        raise ValueError("Hãy xuất lại ONNX đúng phiên bản trước khi đo")
    manifest = read_json(DATA / "manifest.json")
    if read_json(MODELS / "catalog.json")["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("Mô hình không cùng phiên bản dữ liệu")
    inputs = uci_cases()
    texts = [r["text"] for r in inputs]
    tf = joblib.load(MODELS / "spam_tfidf.joblib")
    rf = joblib.load(MODELS / "spam_rf.joblib")
    session = cpu_session()
    X = np.ascontiguousarray(tf.transform(texts).toarray(), dtype=np.float32)
    batch = [X[i:i + 1] for i in range(len(texts))]

    def native(x):
        return rf.predict(x)

    def runtime(x):
        return session.run(None, {"X": x})[0]

    funcs = {"sklearn": native, "onnx": runtime}
    rows, timings = [], []
    for r, x in zip(inputs, batch):
        out, prob = session.run(None, {"X": x})
        a, b = int(native(x)[0]), int(out[0])
        rows.append(dict(id=r["id"], uci_line=int(r["id"].split("-")[1]),
                         split="validation", validation_position=r["validation_position"],
                         text_sha256=sha(r["text"].encode()), true=int(r["label"]),
                         sklearn=a, onnx=b, match=int(a == b),
                         prob_sklearn=float(rf.predict_proba(x)[0, 1]), prob_onnx=float(prob[0, 1])))
    for _ in range(WARMUPS):
        for x in batch:
            for fn in funcs.values():
                fn(x)
    # Đổi thứ tự xen kẽ, để mỗi cách chạy đứng trước đúng nửa số lượt.
    for i in range(ROUNDS):
        for j, x in enumerate(batch):
            names = list(funcs) if (i + j) % 2 == 0 else list(reversed(funcs))
            row = {"round": i + 1, "id": inputs[j]["id"], "first": names[0]}
            for name in names:
                row[name] = timed_ms(funcs[name], x)
            timings.append(row)
    write_csv(METRICS / "onnx_cases.csv", rows)
    write_csv(METRICS / "onnx_times_ms.csv", timings)
    stats = {}
    for name in funcs:
        ms = [r[name] for r in timings]
        stats[name] = {"p50_ms": float(np.median(ms)), "p95_ms": percentile95(ms),
                       "bytes": (PATH if name == "onnx" else MODELS / "spam_rf.joblib").stat().st_size}
    result = dict(matched=sum(r["match"] for r in rows), total=len(rows), per_engine=len(timings),
                  warmup_per_engine=WARMUPS * len(batch), rounds=ROUNDS, batch=1,
                  scope="RF only, same dense float32, 1 CPU thread, no TF-IDF or HTTP",
                  environment=machine(), model=meta,
                  source=dict(dataset_id=manifest["dataset_id"], corpus=SOURCES["spam"]["version"],
                              url=SOURCES["spam"]["official"], raw_sha256=SOURCES["spam"]["sha256"],
                              split="validation",
                              split_sha256=manifest["tasks"]["spam"]["splits"]["validation"]["sha256"],
                              selection="First 10 ham and first 10 spam in frozen validation order, interleaved",
                              cases_sha256=digest(METRICS / "onnx_cases.csv")),
                  **stats, p95_ratio=stats["sklearn"]["p95_ms"] / stats["onnx"]["p95_ms"],
                  max_probability_gap=max(abs(r["prob_sklearn"] - r["prob_onnx"]) for r in rows))
    write_json(METRICS / "benchmark.json", result)
    print(result)
    if result["matched"] < 20:
        raise SystemExit("Chưa đạt 20/20. Giữ bản gốc, kiểm tra thứ tự lớp và đặc trưng.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
