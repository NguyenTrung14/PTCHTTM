"""Kiểm lại C1, C3, C6 từ dự đoán lưu sẵn. Không chạy test, huấn luyện hay mạng."""
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import quantiles

from app import team
from ops.model_adapter import verify


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def p95(items, column):
    values = [float(x[column]) for x in items]
    team.require(all(math.isfinite(x) and x >= 0 for x in values), "Dãy độ trễ không hợp lệ.")
    return quantiles(values, n=100, method="inclusive")[94]


def score(table, validation, summary, candidate):
    team.require(len(table) == len(validation) == int(summary["n"]), "Sai số dòng validation.")
    for row, key in zip(table, validation, strict=True):
        team.require(row["id"] == key and row["true"] == validation[key]["label"]
                     and row["pred"] in ("0", "1"), "Sai ID hoặc nhãn validation.")
    counts = Counter((r["true"], r["pred"]) for r in table)
    tn, fp, fn, tp = [counts[a, b] for a in "01" for b in "01"]
    macro = sum(v / max(1, 2 * v + fp + fn) for v in (tn, tp))
    latency = p95(table, "latency_ms")
    team.require([tn, fp, fn, tp] == [int(summary[k]) for k in ("tn", "fp", "fn", "tp")],
                 "Ma trận nhầm lẫn không khớp.")
    for r in (summary, candidate):
        team.require(math.isclose(float(r["macro_f1"]), macro, abs_tol=1e-12, rel_tol=0)
                     and math.isclose(float(r["p95_ms"]), latency, abs_tol=1e-9, rel_tol=0),
                     "Sai macro-F1 hoặc p95.")
    return dict(model_id=candidate["model_id"], macro_f1=macro, p95_ms=latency,
                tn=tn, fp=fp, fn=fn, tp=tp)


def check_onnx(folder, validation):
    cases = rows(folder / "onnx_cases.csv")
    times = rows(folder / "onnx_times_ms.csv")
    bench = team.read_json(folder / "benchmark.json")
    src = bench["source"]
    team.require(team.sha(folder / "onnx_cases.csv") == src["cases_sha256"]
                 and src["split"] == "validation" and src["dataset_id"] == team.DATASET
                 and len(cases) == len({r["id"] for r in cases}) == bench["total"] == 20
                 and len(times) == bench["per_engine"]
                 and Counter(r["id"] for r in times) == {r["id"]: bench["rounds"] for r in cases},
                 "Sai nguồn, số mẫu hoặc lượt C6.")
    for case in cases:
        ref = validation[case["id"]]
        team.require(case["true"] == ref["label"] and case["split"] == "validation"
                     and case["text_sha256"] == hashlib.sha256(ref["text"].encode()).hexdigest(),
                     "Dữ liệu C6 khác validation.")
    matches = sum(x["sklearn"] == x["onnx"] for x in cases)
    team.require(matches == bench["matched"], "Số nhãn khớp C6 thay đổi.")
    report = dict(matched=matches, total=len(cases), per_engine=len(times))
    for engine in ("sklearn", "onnx"):
        latency = p95(times, engine)
        team.require(math.isclose(latency, bench[engine]["p95_ms"], abs_tol=1e-9, rel_tol=0),
                     "Sai p95 C6.")
        report[engine] = dict(correct=sum(r[engine] == r["true"] for r in cases), p95_ms=latency)
    return report


def audit():
    proof = verify()
    tv1, tv2 = Path(os.environ["TV1_ROOT"]), team.tv2()
    ev, metrics = tv2 / "evidence", tv1 / "results/metrics"
    manifest = team.read_json(tv1 / "data/manifest.json")
    c1 = team.read_json(ev / "c1_approved.json")
    c3 = rows(ev / "reload_validation.csv")
    report = dict(dataset_id=proof["dataset_id"], versions=proof["versions"],
                  files_verified=len(proof["sha256"]), validation={}, reload={})
    for task, version in proof["versions"].items():
        spec = manifest["tasks"][task]
        raw = spec["source"]
        team.require(team.sha(tv1 / "data/raw" / raw["file"]) == raw["sha256"],
                     "Tệp nguồn khác hồ sơ TV1.")
        val = team.source(task)
        team.require(len(val) == spec["splits"]["validation"]["n"], "Sai kích thước validation.")
        block = c1["tasks"][task]
        algorithms = {r["model"]: r for r in block["candidates"]}
        summaries = rows(ev / f"{task}_validation.csv")
        team.require(len(summaries) == len(algorithms) == 4, "Thiếu ứng viên C1.")
        result = {}
        for row in summaries:
            algo = row["model"]
            choice = algorithms[algo]
            team.require(choice["model_id"] == row["model_id"] and row["status"] == "OK"
                         and row["task"] == task and row["dataset_id"] == proof["dataset_id"],
                         "Sai thông tin ứng viên C1.")
            if algo in ("svm", "rf"):
                table = rows(metrics / f"{task}_{algo}_validation.csv")
            else:
                table = rows(tv2 / "artifacts" / f"{task}_{algo}" / "predictions.csv")
            result[algo] = score(table, val, row, choice)
            if choice["model_id"] == version:
                chosen = {r["id"]: r["pred"] for r in table}
                matched = sum(r["before"] == r["after"] == chosen[r["id"]]
                              for r in c3 if r["task"] == task)
                team.require(matched == 10, "Kết quả nạp lại C3 lệch dự đoán validation.")
                report["reload"][task] = matched
        best = min(result, key=lambda k: (-result[k]["macro_f1"], result[k]["p95_ms"]))
        team.require(len(result) == 4 and best == block["selected"] and result[best]["model_id"] == version,
                     "C1 và C3 không cùng mô hình.")
        report["validation"][task] = dict(n=len(val), models=result)
        if task == "spam":
            report["onnx"] = check_onnx(metrics, val)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
