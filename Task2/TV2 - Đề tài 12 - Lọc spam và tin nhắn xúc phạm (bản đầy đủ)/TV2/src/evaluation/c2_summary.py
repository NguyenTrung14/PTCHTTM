"""E2. Chỉ đọc kết quả tổng hợp C2 do TV1 giao. Không nạp mô hình hoặc tập test."""
import argparse
import csv
from math import isclose
from pathlib import Path
from .data import read_json, read_csv, digest, check, LABELS


def collect(tv1, root):
    source = tv1 / "results/metrics/official_test"
    path = root / "evidence/c1_approved.json"
    decision = read_json(path)
    check(decision["approved_by_tv2"] is True and decision["same_machine_confirmed"] is True,
          "Chưa có C1")
    result = []
    for task in LABELS:
        ref = read_json(source / f"{task}_c1.json")
        check(ref["sha256"] == digest(path) and ref["decision"] == decision,
              "C2 không dùng đúng quyết định C1")
        block = decision["tasks"][task]
        selected = next(r for r in block["candidates"] if r["model"] == block["selected"])
        row, = read_csv(source / f"{task}.csv")
        check(row["task"] == task and row["split"] == "test"
              and row["model"] == selected["model"] and row["model_id"] == selected["model_id"],
              "Sai tác vụ, tập hoặc mã phiên bản C2")
        tn, fp, fn, tp = (int(row[k]) for k in ["tn", "fp", "fn", "tp"])
        n = tn + fp + fn + tp
        expected = read_json(root / "evidence/B1/manifest.json")["tasks"][task]["splits"]["test"]["n"]
        check(min(tn, fp, fn, tp) >= 0 and n == int(row["n"]) == expected, "Sai ma trận C2")
        actual = dict(accuracy=(tn+tp)/n, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                      macro_f1=tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn))
        check(all(isclose(float(row[k]), v, abs_tol=1e-12, rel_tol=0) for k,v in actual.items()),
              "Điểm C2 khác ma trận nhầm lẫn")
        result.append({k:row[k] for k in ["task", "split", "model", "model_id", "n",
                                         *actual.keys(), "tn", "fp", "fn", "tp"]})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tv1", required=True, type=Path)
    args = p.parse_args()
    try:
        result = collect(args.tv1, Path("."))
    except FileNotFoundError as e:
        raise SystemExit("[CHỜ KẾT QUẢ] Thiếu " + Path(e.filename).name + ". Liên hệ TV1.") from None
    dest = Path("evidence/c2_test_summary.csv")
    with dest.open("x", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=result[0].keys())
        out.writeheader()
        out.writerows(result)
    print("Đã đối chiếu hai dòng test do TV1 giao", dest)


if __name__ == "__main__":
    main()
