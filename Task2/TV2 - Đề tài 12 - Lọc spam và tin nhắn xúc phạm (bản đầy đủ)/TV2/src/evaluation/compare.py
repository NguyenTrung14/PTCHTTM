"""C1. Đọc bằng chứng validation, tính lại các chỉ số và chốt độc lập từng bộ lọc."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path

from .data import LABELS, check, digest, load, read_csv, read_json, verify_labels
from .metrics import percentile95, scores

NAMES = {"svm": "SVM", "rf": "Random Forest", "bi_gru": "Bi-GRU", "distilbert": "DistilBERT"}
CLASSIC = ("svm", "rf")
PROTOCOL = {"warmup": 30, "threads": 1, "batch": 1}
POINTS = ("n", "accuracy", "precision", "recall", "f1", "macro_f1", "tn", "fp", "fn", "tp", "p95_ms")
FIELDS = ["task", "model", "dataset_id", "model_id", *POINTS, "source", "status"]
ERRORS = (OSError, KeyError, TypeError, ValueError, AttributeError, csv.Error)
WAIT = "[CHỜ KẾT QUẢ]"


def choose(candidates):
    """Ưu tiên điểm chưa làm tròn, sau đó p95. Nếu hòa cả hai, giữ thứ tự B1/B2."""
    check(len(candidates) == 4 and {r["model"] for r in candidates} == set(NAMES),
          "Cần đủ bốn ứng viên khác nhau")
    for r in candidates:
        p = float(r["p95_ms"])
        check(0 <= float(r["macro_f1"]) <= 1 and isfinite(p) and p > 0,
              "Điểm hoặc độ trễ không hợp lệ")
    return min(candidates, key=lambda r: (-float(r["macro_f1"]), float(r["p95_ms"])))


def verify_predictions(record, details, val):
    """Kiểm tra từng dòng. Tính lại cả p95 từ dãy thời gian lưu ở độ chính xác gốc."""
    verify_labels(details, val)
    check(all(r["pred"] in ("0", "1") for r in details), "Sai kiểu dự đoán")
    actual = scores([r["label"] for r in val], [int(r["pred"]) for r in details])
    actual["p95_ms"] = percentile95([float(r["latency_ms"]) for r in details])
    for k in POINTS:
        check(float(record[k]) == actual[k], f"Không tái lập được {k}")
    check(actual["p95_ms"] > 0, "p95 không dương")


def verify_audit(audit, manifest, task):
    check(audit["dataset_id"] == manifest["dataset_id"]
          and audit["test_used_for_selection"] is False
          and audit["model_scoring_splits"] == ["validation"], "B6 thiếu xác nhận cách ly test")
    block = audit["tasks"][task]
    spec = manifest["tasks"][task]
    check(all(block[k] is True for k in ("regenerated_split_matches",
              "train_only_vocabulary_and_idf_match", "validation_predictions_and_metrics_match"))
          and block["unique_ids"] == block["unique_texts"] == spec["clean_n"]
          and all(block["counts"][s] == spec["splits"][s]["counts"]
                  for s in ("train", "validation")), "B6 không khớp A5 hoặc B1")


def verify_bundle(folder, record):
    cfg = read_json(folder / "config.json")
    same = ("model_id", "task", "model", "dataset_id", "train_sha256", "validation_sha256", "seed", "mode")
    check(all(cfg[k] == record[k] for k in same) and cfg["labels"] == LABELS[record["task"]],
          "Sai phiên bản, mô hình, tác vụ hoặc thiếu nhãn")
    needed = ({"vocab.json", "weights.safetensors"} if record["model"] == "bi_gru" else
              {"hf/config.json", "hf/model.safetensors", "hf/tokenizer.json"})
    check(needed.issubset(cfg["files"]), "Thiếu trọng số hoặc bộ mã hóa")
    for name, expected in cfg["files"].items():
        path = (folder / name).resolve()
        check(path.is_relative_to(folder.resolve()) and digest(path) == expected,
              "Sai tệp mô hình hoặc mã băm")


def candidate(tv1, root, catalog, manifest, val, task, algo):
    name = f"{task}_{algo}"
    if algo in CLASSIC:
        rows = read_csv(tv1 / "results/metrics/validation.csv")
        matches = [r for r in rows if r["task"] == task and r["model"] == algo]
        check(len(matches) == 1, "Thiếu hoặc trùng một lượt B1")
        rec = matches[0]
        ref = catalog["tasks"][task]
        spec = ref["models"][algo]
        check(rec["model_id"] == spec["version"] and spec["train_params"]["random_state"] == 42 and
              digest(tv1 / f"models/{name}.joblib") == spec["sha256"] and
              digest(tv1 / f"models/{task}_tfidf.joblib") == ref["tfidf_sha256"],
              "Sai phiên bản B1 hoặc TF-IDF")
        info = catalog["latency"]
        check(info["input"] == "normalized text" and info["samples"] == "all validation rows in file order",
              "Khác phạm vi đo B1")
        path = tv1 / f"results/metrics/{name}_validation.csv"
        source = "evidence/B1/" + path.name
    else:
        folder = root / "artifacts" / name
        rec = info = read_json(folder / "metrics.json")
        check(rec["mode"] == "main" and rec["split"] == "validation" and rec["seed"] == manifest["seed"],
              "Phải dùng lượt chính B2, đúng seed và tập validation")
        check(rec["machine"] == catalog["environment"]["cpu"] and
              all(rec["environment"][k] == catalog["environment"][k] for k in ("cpu", "os", "logical_cpus")),
              "Cấu hình máy đo khác B1")
        check(rec["device"] == "cpu" and rec["unit"] == "ms" and rec["percentile"] == "linear"
              and rec["scope"] == "normalized text -> encode -> classifier -> int",
              "Sai phạm vi, đơn vị hoặc cách tính p95")
        splits = manifest["tasks"][task]["splits"]
        check(all(rec[f"{s}_sha256"] == splits[s]["sha256"] for s in ("train", "validation")),
              "Sai dấu vân tay tập train hoặc validation")
        verify_bundle(folder, rec)
        path = folder / "predictions.csv"
        source = path.relative_to(root).as_posix()
    check(all(info[k] == v for k, v in PROTOCOL.items()), "Khác quy ước đo độ trễ")
    check(rec["task"] == task and rec["model"] == algo and rec["model_id"].strip()
          and rec["dataset_id"] == manifest["dataset_id"], "Khác tác vụ, ứng viên hoặc dữ liệu")
    details = read_csv(path)
    verify_predictions(rec, details, val)
    if algo in CLASSIC:
        # Chỉ chép các cột số và mã mẫu đã kiểm tra. Không chép nội dung tin.
        write_rows(root / source, details, ["id", "true", "pred", "latency_ms"])
    return {**{k: rec[k] for k in FIELDS if k in rec}, "source": source, "status": "OK"}


def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def reason(exc):
    if isinstance(exc, OSError):
        return "Thiếu hoặc không đọc được " + Path(exc.filename or "tệp").name
    if isinstance(exc, ValueError) and "could not convert" not in str(exc):
        return str(exc)
    return "Sai cấu trúc bằng chứng"


def table(task, rows, selected):
    title = "Tin rác (UCI SMS)" if task == "spam" else "Lời lẽ xúc phạm (OLID A)"
    lines = [f"## {title}", "", "| Mô hình | N | Accuracy | Precision | Recall | Macro-F1 | p95 (ms) | FP / FN |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        name = NAMES[r["model"]]
        if r["status"] != "OK":
            lines.append(f"| {name} | — | — | — | — | {WAIT} | — | — |")
            continue
        label = f"[{name}](../../{r['source']})"
        if selected == r["model"]:
            label = f"**{label}**"
        cells = [f"{float(r[k]):.4f}".replace(".", ",")
                 for k in ("accuracy", "precision", "recall", "macro_f1", "p95_ms")]
        lines.append(f"| {label} | {r['n']} | " + " | ".join(cells) + f" | {r['fp']} / {r['fn']} |")
    lines += ["", f"[Bảng đủ độ chính xác và ma trận nhầm lẫn](../../evidence/{task}_validation.csv)", ""]
    if selected:
        ordered = sorted(rows, key=lambda r: (-float(r["macro_f1"]), float(r["p95_ms"])))
        top, second = ordered[:2]
        gap = float(top["macro_f1"]) - float(second["macro_f1"])
        if gap:
            why = "macro-F1 cao hơn " + NAMES[second["model"]] + f" {gap:.6g}".replace(".", ",")
        elif float(top["p95_ms"]) < float(second["p95_ms"]):
            why = "macro-F1 bằng đối thủ gần nhất và p95 thấp hơn"
        else:
            why = "hòa cả hai chỉ số, giữ thứ tự ứng viên theo quy ước TV1, cần nhóm xác nhận"
        lines.append(f"Chọn **{NAMES[selected]}** vì {why}. Mã bộ lọc là `{top['model_id']}`.")
    else:
        lines.append(f"{WAIT} Chưa chốt tác vụ này.")
    return lines + [""]


def compare(tv1: Path, root: Path):
    tv1, root = Path(tv1), Path(root)
    out = root / "evidence"
    archive = out / "B1"
    report = root / "reports/TV2"
    archive.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    issues, sections = [], []
    decision = dict(dataset_id=None, approved_by_tv2=False, same_machine_confirmed=False,
                    machine=None, tasks={})
    try:
        manifest = read_json(tv1 / "data/manifest.json")
        catalog = read_json(tv1 / "models/catalog.json")
        decision.update(dataset_id=manifest["dataset_id"], machine=catalog["environment"]["cpu"])
        check(decision["machine"].strip(), "Thiếu cấu hình CPU")
        write_json(archive / "manifest.json", manifest)
        write_json(archive / "catalog.json", catalog)
    except ERRORS as exc:
        issues.append(reason(exc))
        manifest = catalog = None
    try:
        audit = read_json(tv1 / "results/metrics/audit.json")
        write_json(archive / "audit.json", audit)
    except ERRORS as exc:
        issues.append("B6 · " + reason(exc))
        audit = None
    classical = []
    for task in LABELS:
        block = dict(selected=None, validation_sha256=None, candidates=[])
        decision["tasks"][task] = block
        rows, val, audit_ok = [], None, False
        try:
            if manifest and catalog:
                block["validation_sha256"] = manifest["tasks"][task]["splits"]["validation"]["sha256"]
                _, val, _ = load(tv1, task)
                if audit:
                    verify_audit(audit, manifest, task)
                    audit_ok = True
        except ERRORS as exc:
            issues.append(f"{task} · " + reason(exc))
        for algo in NAMES:
            try:
                check(val is not None, "Thiếu đối chiếu A5/B1")
                row = candidate(tv1, root, catalog, manifest, val, task, algo)
                if algo in CLASSIC:
                    classical.append(row)
            except ERRORS as exc:
                issues.append(f"{task} / {NAMES[algo]} · " + reason(exc))
                row = dict(task=task, model=algo, dataset_id=decision["dataset_id"], status=WAIT)
            rows.append(row)
            block["candidates"].append({k: row.get(k) for k in ("model", "model_id", "macro_f1", "p95_ms")})
        if audit_ok and all(r["status"] == "OK" for r in rows):
            block["selected"] = choose(rows)["model"]
        write_rows(out / f"{task}_validation.csv", rows, FIELDS)
        sections.extend(table(task, rows, block["selected"]))
    write_rows(archive / "validation.csv", classical, FIELDS)
    ready = not issues and all(b["selected"] for b in decision["tasks"].values())
    decision.update(approved_by_tv2=ready, same_machine_confirmed=ready)
    target = out / ("c1_approved.json" if ready else "c1_pending.json")
    write_json(target, decision)
    if not ready and (out / "c1_approved.json").exists():
        # Đóng cổng C2 nếu bằng chứng trong thư mục này đã thay đổi.
        write_json(out / "c1_approved.json", decision)
    lines = ["# C1. Chọn hai bộ lọc trên tập xác thực", "",
             f"Dữ liệu `{decision['dataset_id'] or WAIT}`. CPU {decision['machine'] or WAIT}.",
             "Mỗi bộ lọc nhận từng tin đã chuẩn hóa. Tính cả mã hóa và phân loại, "
             "loại thời gian nạp, HTTP và ghi tệp. Dùng một luồng, làm nóng 30 lượt rồi đo "
             "toàn bộ N tin theo thứ tự tệp. p95 nội suy tuyến tính, đơn vị mili giây.", "",
             "Precision và recall tính cho spam hoặc OFF. FP là báo nhầm, FN là bỏ sót. "
             "Xếp hạng theo macro-F1 gốc, hòa thì lấy p95 nhỏ hơn. Chỉ bảng hiển thị làm tròn. "
             "Nhấn vào tên mô hình để xem dự đoán theo mã mẫu.", "", *sections,
             f"[Quyết định C1](../../evidence/{target.name})", ""]
    for name in ("manifest.json", "catalog.json", "audit.json", "validation.csv"):
        if (archive / name).is_file():
            lines.append(f"- [TV1 · {name}](../../evidence/B1/{name})")
    if issues:
        lines += ["", "## Cần bổ sung trước C2", "", *["- " + item for item in issues]]
    lines += ["", "C2 thuộc TV1. Điểm test chưa được đưa vào các bảng trên.", ""]
    (report / "C1.md").write_text("\n".join(lines), encoding="utf-8")
    return decision, issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv1", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    decision, issues = compare(args.tv1, args.root)
    if issues:
        print(WAIT, *issues, sep="\n")
        raise SystemExit(2)
    print("C1", {k: v["selected"] for k, v in decision["tasks"].items()})
