"""E2. Kiểm tra riêng nguồn B1/B2 và C3 trên validation thật, không mở test hoặc dữ liệu demo."""
import argparse
import csv
import os
from pathlib import Path
import re
from .data import check, digest, load, read_csv, read_json
from .compare import choose, verify_audit, verify_predictions
from ..models.bundle import load_bundle, write, validate, ids, TOKEN

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "evidence"


def example(val):
    import joblib
    from tokenizers import Tokenizer
    a = ROOT / "artifacts"
    f = a / "spam_svm/tfidf.joblib"
    check(digest(f) == read_json(E / "B1/catalog.json")["tasks"]["spam"]["tfidf_sha256"],
          "Sai bộ TF-IDF của B1")
    vector = joblib.load(f)
    vocab = read_json(a / "spam_bi_gru/vocab.json")
    tok = Tokenizer.from_file(str(a / "spam_distilbert/hf/tokenizer.json"))
    for row in val:
        text = row["text"]
        if not re.fullmatch("[a-z ]+[.!?]?", text) or not 4 <= len(re.findall(TOKEN, text)) <= 6:
            continue
        gru = ids(text, vocab, 80)
        bert = tok.encode(text)
        v = vector.transform([text])
        if 1 not in gru and len(bert.ids) <= 8 and v.nnz:
            return dict(id=row["id"], task="spam", source="UCI SMS Spam Collection",
                        split="validation", label=row["label"], tfidf_nnz=int(v.nnz),
                        tfidf_width=v.shape[1], gru_ids=gru, bert_ids=bert.ids,
                        attention_mask=bert.attention_mask)
    raise ValueError("Không tìm thấy mẫu đủ ngắn")


def select(val):
    chosen = []
    counts = [0,0]
    for row in val:
        y = row["label"]
        text = row["text"]
        if counts[y] >= 5 or not 1 <= len(text.strip()) <= 500 or validate(text) != text:
            continue
        chosen.append(row)
        counts[y] += 1
        if counts == [5,5]:
            return chosen
    raise ValueError("Không đủ 5 mẫu hợp lệ cho mỗi nhãn")


def run(tv1):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from ..models.service import load_registered, local_client, predict_one
    c1 = read_json(E / "c1_approved.json")
    versions = read_json(E / "versions.json")
    manifest = read_json(tv1 / "data/manifest.json")
    audit = read_json(tv1 / "results/metrics/source_audit.json")
    check(c1["approved_by_tv2"] and versions["c1_sha256"] == digest(E / "c1_approved.json")
          and audit["dataset_id"] == versions["dataset_id"] == c1["dataset_id"], "Sai phiên bản C1/C3")
    report = {"dataset_id": c1["dataset_id"], "split":"validation", "tasks":{}}
    selected, all_rows = {}, []
    for task in ("spam", "offensive"):
        train, val, data_id = load(tv1, task)
        check(data_id == c1["dataset_id"], "Sai dữ liệu")
        verify_audit(read_json(tv1 / "results/metrics/audit.json"), manifest, task)
        spec = manifest["tasks"][task]
        ref = audit["tasks"][task]
        check(ref["raw_sha256"] == spec["source"]["sha256"] and ref["fixture_text_matches"] == 0
              and all(ref["splits"][s]["sha256"] == spec["splits"][s]["sha256"]
                      for s in ("train","validation")), "Sai đối chiếu của TV1")
        items = read_csv(E / f"{task}_validation.csv")
        check(choose(items)["model_id"] == versions["tasks"][task]["model_id"], "Sai bản thắng")
        n = 0
        for item in items:
            algo = item["model"]
            folder = ROOT / "artifacts" / f"{task}_{algo}"
            cfg = read_json(folder / "config.json")
            check(cfg["mode"] == "main" and cfg["model_id"] == item["model_id"]
                  and cfg["dataset_id"] == data_id and not cfg.get("added_ids"), "Sai bản chính")
            if algo in ("bi_gru", "distilbert"):
                check(cfg["train_size"] == len(train) and cfg["validation_size"] == len(val)
                      and all(cfg[s+"_sha256"] == spec["splits"][s]["sha256"]
                              for s in ("train", "validation")), "B2 không khớp tập A5")
            details = read_csv(ROOT / item["source"])
            verify_predictions(item, details, val)
            n += len(details)
        if task == "spam":
            write(E / "representation_real.json", example(val))
        selected[task] = select(val)
        report["tasks"][task] = dict(source=spec["source"], train_n=len(train), validation_n=len(val),
                                    train_sha256=spec["splits"]["train"]["sha256"],
                                    validation_sha256=spec["splits"]["validation"]["sha256"],
                                    predictions_rechecked=n, chosen_ids=[r["id"] for r in selected[task]])
    client = local_client(ROOT)
    for task, fixed in selected.items():
        entry = versions["tasks"][task]
        bundle = ROOT / "artifacts" / f"{task}_{entry['model']}"
        run_direct, model_id = load_bundle(bundle)
        check(model_id == entry["model_id"], "Sai mã mô hình")
        reference = {r["id"]:int(r["pred"]) for r in read_csv(bundle / "predictions.csv")}
        before = [run_direct(r["text"]) for r in fixed]
        del run_direct
        restored = load_registered(ROOT, client, task, entry)
        after = [predict_one(restored, r["text"]) for r in fixed]
        del restored
        for row, x, y in zip(fixed, before, after, strict=True):
            check(x == reference[row["id"]], "Sai dự đoán trước khi đóng gói")
            all_rows.append(dict(task=task, id=row["id"], true=row["label"], before=x, after=y,
                                 match=x == y, model_id=model_id, uri=entry["uri"]))
        matches = sum(x == y for x,y in zip(before,after,strict=True))
        report["tasks"][task]["reload_matches"] = matches
        print(task, entry["uri"], matches, "/10")
    target = E / "reload_validation.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=all_rows[0])
        out.writeheader()
        out.writerows(all_rows)
    report["reload_sha256"] = digest(target)
    write(E / "report_sources.json", report)
    check(all(r["match"] for r in all_rows), "Nhãn không khớp sau nạp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv1", type=Path, required=True)
    run(parser.parse_args().tv1.resolve())
