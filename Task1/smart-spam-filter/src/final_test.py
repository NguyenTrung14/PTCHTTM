"""C2. Không có đường chạy mặc định tới test. Cần đủ C1, phiên bản và cờ xác nhận."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from math import isfinite
from numbers import Integral
from .common import (DATA, METRICS, MODELS, TASKS, digest, get_split, read_csv,
                     read_json, write_csv, write_json)
from .evaluate import choose, scores
from .predict import load_pair

ALGORITHMS = ("svm", "rf", "bi_gru", "distilbert")
OUT = METRICS / "official_test"


def template():
    manifest = read_json(DATA / "manifest.json")
    base_rows = read_csv(METRICS / "validation.csv")
    catalog = read_json(MODELS / "catalog.json")
    expected = {(t, m) for t in TASKS for m in ALGORITHMS[:2]}
    if (len(base_rows) != 4 or {(r["task"], r["model"]) for r in base_rows} != expected
            or catalog["dataset_id"] != manifest["dataset_id"]):
        raise ValueError("Thiếu điểm B1 hoặc sai phiên bản dữ liệu")
    for r in base_rows:
        model = catalog["tasks"][r["task"]]["models"][r["model"]]
        if r["dataset_id"] != manifest["dataset_id"] or model["version"] != r["model_id"]:
            raise ValueError("Hồ sơ mô hình và bảng xác thực không cùng phiên bản")
    spec = dict(dataset_id=manifest["dataset_id"], approved_by_tv2=False,
                same_machine_confirmed=False, machine=catalog["environment"]["cpu"],
                tasks={})
    for task in TASKS:
        rows = [{k: r[k] for k in ("model", "model_id", "macro_f1", "p95_ms")}
                for r in base_rows if r["task"] == task]
        rows.extend(dict(model=name, model_id=None, macro_f1=None, p95_ms=None)
                    for name in ALGORITHMS[2:])
        spec["tasks"][task] = dict(selected=None, candidates=rows,
                                   validation_sha256=manifest["tasks"][task]["splits"]["validation"]["sha256"])
    return spec


def verify(decision, reference):
    """Không chạm tới tập test trong khi kiểm tra quyết định và điểm xác thực."""
    if decision.get("approved_by_tv2") is not True or decision.get("same_machine_confirmed") is not True:
        raise ValueError("Chờ TV2 xác nhận C1 và đo trên cùng máy")
    if any(decision.get(k) != reference[k] for k in ("dataset_id", "machine")):
        raise ValueError("Sai phiên bản dữ liệu hoặc máy đo")
    selected = {}
    for task in TASKS:
        block = decision["tasks"][task]
        ref = reference["tasks"][task]
        if block["validation_sha256"] != ref["validation_sha256"]:
            raise ValueError("Không cùng tập xác thực")
        rows = block["candidates"]
        if len(rows) != 4 or {r["model"] for r in rows} != set(ALGORITHMS):
            raise ValueError(f"Chưa đủ bốn thuật toán riêng cho {task}")
        for row in rows:
            if not isinstance(row.get("model_id"), str) or not row["model_id"].strip():
                raise ValueError("Thiếu mã phiên bản")
            f, p = float(row["macro_f1"]), float(row["p95_ms"])
            if not (0 <= f <= 1 and isfinite(p) and p > 0):
                raise ValueError("Điểm hoặc độ trễ không hợp lệ")
            if row["model"] in ALGORITHMS[:2]:
                orig = next(r for r in ref["candidates"] if r["model"] == row["model"])
                if (row["model_id"] != orig["model_id"] or f != float(orig["macro_f1"])
                        or p != float(orig["p95_ms"])):
                    raise ValueError("Sai điểm hoặc phiên bản mô hình cổ điển")
        winner = choose(rows)
        if block.get("selected") != winner["model"]:
            raise ValueError(f"Chưa chốt đúng quy tắc macro-F1 và p95 cho {task}")
        selected[task] = winner
    return selected


def model_runner(task, winner, adapter=None):
    if winner["model"] in ALGORITHMS[:2]:
        run, version = load_pair(task, winner["model"])
    else:
        # TV2 cung cấp adapter cục bộ cho bộ lọc đã chốt, không tự cài mô hình học sâu.
        if adapter is None:
            from .tv2_adapter import load_selected
            adapter = load_selected
        run, version = adapter(task, winner["model"])
    if not callable(run) or version != winner["model_id"]:
        raise ValueError("Bộ lọc đã nạp không đúng phiên bản C1")
    return run


def score_once(task, winner, runner, out=OUT, reader=get_split):
    """Tạo khóa độc quyền trước lần dự đoán. Dừng khi có lỗi, không tự chạy lại."""
    out.mkdir(parents=True, exist_ok=True)
    lock = out / f"{task}.lock"
    result_path = out / f"{task}.csv"
    if result_path.exists() or lock.exists():
        raise FileExistsError(f"Đã mở lượt kiểm thử {task}. Không chấm lại.")
    rows = reader(task, "test")
    with lock.open("x", encoding="utf8") as f:
        f.write(datetime.now(timezone.utc).isoformat() + "\n" + winner["model_id"])
    pred = [runner(r["text"]) for r in rows]
    truth = [int(r["label"]) for r in rows]
    metric = scores(truth, pred)
    errors = [dict(id=r["id"], true=y, pred=int(p), error="FP" if p else "FN")
              for r, y, p in zip(rows, truth, pred) if y != p]
    write_csv(out / f"{task}_errors.csv", errors, ["id", "true", "pred", "error"])
    write_csv(result_path, [dict(task=task, split="test", model=winner["model"],
                                 model_id=winner["model_id"], **metric)])
    return metric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--run-once", action="store_true")
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    ref = template()
    if not args.decision:
        if args.run_once:
            parser.error("Thiếu quyết định C1")
        write_json(METRICS / "c1_template.json", ref)
        print("Đã tạo mẫu C1. Chưa chấm test.")
        return
    decision = read_json(args.decision)
    try:
        choices = verify(decision, ref)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"C1 chưa hợp lệ. {exc}")
    if not args.run_once:
        print("C1 hợp lệ. Chưa chấm test.", choices)
        return
    targets = [args.task] if args.task else list(TASKS)
    if any((OUT / f"{t}{ext}").exists() for t in targets for ext in (".lock", ".csv")):
        parser.error("Đã có lượt kiểm thử. Nếu còn tác vụ chưa chấm, chọn riêng bằng --task.")
    runners = {t: model_runner(t, choices[t]) for t in targets}
    # Thử từng bộ lọc trên validation trước khi tạo khóa hoặc đọc test.
    for task in targets:
        row = get_split(task, "validation")[0]
        label = runners[task](row["text"])
        if not isinstance(label, Integral) or label not in (0, 1):
            parser.error("Hàm dự đoán phải trả về một số nguyên 0 hoặc 1")
    for task in targets:
        write_json(OUT / f"{task}_c1.json", dict(decision=decision, sha256=digest(args.decision)))
        print(task, score_once(task, choices[task], runners[task]))


if __name__ == "__main__":
    main()
