"""Đối chiếu TV1 và TV2 tại máy. Chỉ đọc metadata của test, không nạp mô hình."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

LABELS = {"spam": {"ham": 0, "spam": 1}, "offensive": {"NOT": 0, "OFF": 1}}
RAW = {"spam": "sms.zip", "offensive": "olid-training-v1.0.tsv"}
HF = ("config.json", "model.safetensors", "special_tokens_map.json",
      "tokenizer.json", "tokenizer_config.json", "vocab.txt")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _splits(tv1, task, spec, ref, audit):
    data = tv1 / "data"
    _check(spec["labels"] == LABELS[task] and spec["source"] == ref["source"]
           and spec["source"]["file"] == RAW[task]
           and _sha(data / "raw" / RAW[task]) == spec["source"]["sha256"],
           f"{task}: sai nguồn, nhãn hoặc SHA-256 tệp gốc.")
    index = data / "splits" / f"{task}.csv"
    _check(_sha(index) == spec["index_sha256"], f"{task}: sai mã băm chỉ mục.")
    rows = _csv(index)
    n = spec["clean_n"]
    _check(len(rows) == n == len({r["id"] for r in rows}) == len({r["text_sha256"] for r in rows})
           == audit["unique_ids"] == audit["unique_texts"]
           and set(r["split"] for r in rows) == {"train", "validation", "test"}
           and sum(spec["removed"].values()) + n == sum(spec["raw_counts"].values()) == spec["raw_n"],
           f"{task}: trùng ID, trùng nội dung hoặc sai tổng số mẫu.")
    splits, validation = {}, {}
    for part in ("train", "validation", "test"):
        meta = spec["splits"][part]
        hashes = {r["id"]: r["text_sha256"] for r in rows if r["split"] == part}
        counts = meta["counts"]
        _check(len(hashes) == meta["n"] == sum(counts.values()) and set(counts) == {"0", "1"}
               and counts == audit["counts"][part], f"{task}/{part}: sai số lượng hoặc phân bố.")
        splits[part] = {"n": meta["n"], "counts": counts}
        if part == "test":
            continue  # Không đọc CSV test, không suy ra nhãn riêng lẻ.
        path = data / "splits" / f"{task}_{part}.csv"
        _check(_sha(path) == meta["sha256"] == ref[part + "_sha256"]
               and len(hashes) == ref[part + "_n"], f"{task}/{part}: sai tệp chia tập.")
        items = _csv(path)
        _check(len(items) == len(hashes) and Counter(r["label"] for r in items) == counts
               and {r["id"]: hashlib.sha256(r["text"].encode()).hexdigest() for r in items} == hashes,
               f"{task}/{part}: dữ liệu không khớp chỉ mục TV1.")
        if part == "validation":
            validation = {r["id"]: (r["label"], len(r["text"].strip())) for r in items}
    _check({k: sum(s["counts"][k] for s in splits.values()) for k in ("0", "1")} == spec["clean_counts"],
           f"{task}: sai tổng số mẫu từng lớp.")
    return splits, validation


def _model(tv2, task, dataset, spec, item, choice):
    model_id, package = item["model_id"], item["package"]
    version = str(item["version"])
    best = min(choice["candidates"], key=lambda c: (-float(c["macro_f1"]), float(c["p95_ms"])))
    _check({c["model"] for c in choice["candidates"]} == {"svm", "rf", "bi_gru", "distilbert"}
           and len(choice["candidates"]) == 4 and best["model"] == choice["selected"] == item["model"] == "distilbert"
           and choice["validation_sha256"] == spec["splits"]["validation"]["sha256"]
           and best["model_id"] == model_id and item["labels"] == LABELS[task]
           and re.fullmatch(r"[1-9][0-9]*", version) and item["uri"] == f"models:/TV2-{task}/{version}"
           and re.fullmatch(f"registry/packages/{task}-[a-f0-9]+", package),
           f"{task}: C1 không khớp phiên bản hoặc URI C3.")
    direct, pkg = tv2 / "artifacts" / f"{task}_distilbert", tv2 / package
    bundle = pkg / "data/bundle"
    cfg = _json(direct / "config.json")
    saved_id = cfg.pop("model_id")
    code = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    _check(_sha(direct / "config.json") == _sha(bundle / "config.json")
           and saved_id == model_id == "distilbert-" + code and cfg["mode"] == "main"
           and cfg["dataset_id"] == dataset and cfg["task"] == task and not cfg.get("added_ids")
           and cfg["model"] == "distilbert" and cfg["labels"] == LABELS[task]
           and all(cfg[s + "_sha256"] == spec["splits"][s]["sha256"] for s in ("train", "validation"))
           and set(cfg["files"]) == {"hf/" + name for name in HF},
           f"{task}: sai cấu hình, mã mô hình hoặc nguồn huấn luyện.")
    for key, expected in cfg["files"].items():
        _check(_sha(direct / key) == expected == _sha(bundle / key), f"{task}: sai SHA-256 {key}.")
    for name in ("bundle.py", "service.py"):
        _check(_sha(tv2 / "src/models" / name) == _sha(pkg / "code/tv2_filter" / name),
               f"{task}: mã tiền xử lý hoặc bộ nạp {name} không khớp.")
    store = tv2 / "registry/store/models" / f"TV2-{task}" / f"version-{version}"
    meta = set((store / "meta.yaml").read_text(encoding="utf-8-sig").splitlines())
    model = set(line.strip() for line in (pkg / "MLmodel").read_text(encoding="utf-8-sig").splitlines())
    _check({f"name: TV2-{task}", f"version: {version}", "status: READY", f"source: {package}"} <= meta
           and {f"task: {task}", f"model_id: {model_id}", "loader_module: tv2_filter.service"} <= model
           and all((store / "tags" / k).read_text(encoding="utf-8-sig").strip() == v for k, v in
                   (("model_id", model_id), ("dataset_id", dataset), ("model", "distilbert"))),
           f"{task}: sai hồ sơ MLflow.")
    return len(cfg["files"])


def _verify(tv1, tv2):
    ev = tv2 / "evidence"
    for path in ("data/manifest.json", "models/catalog.json", "results/metrics/audit.json"):
        _check(_sha(tv1 / path) == _sha(ev / "B1" / Path(path).name), f"Sai bản TV1 và B1 ở {path}.")
    manifest, catalog = _json(tv1 / "data/manifest.json"), _json(tv1 / "models/catalog.json")
    audit = _json(ev / "B1/audit.json")
    c1, versions = _json(ev / "c1_approved.json"), _json(ev / "versions.json")
    refs = _json(ev / "report_sources.json")
    dataset = manifest["dataset_id"]
    content = "".join(manifest["tasks"][t]["processed_sha256"] for t in LABELS)
    _check(dataset == manifest["version"] + "-" + hashlib.sha256(content.encode()).hexdigest()[:12]
           and all(d["dataset_id"] == dataset and set(d["tasks"]) == set(LABELS)
                   for d in (manifest, catalog, audit, c1, versions, refs))
           and audit["test_used_for_selection"] is False and audit["model_scoring_splits"] == ["validation"]
           and c1["approved_by_tv2"] is True and c1["same_machine_confirmed"] is True
           and versions["c1_sha256"] == _sha(ev / "c1_approved.json") and versions["registry"] == "registry/store",
           "Sai phiên bản dữ liệu, xác nhận C1 hoặc hồ sơ B1.")
    reload_path = ev / "reload_validation.csv"
    _check(refs["split"] == "validation" and _sha(reload_path) == refs["reload_sha256"], "Sai nguồn C3.")
    rows = _csv(reload_path)
    _check(len(rows) == len({r["id"] for r in rows}) == 20, "C3 phải có 20 ID phân biệt.")
    tasks = {}
    for task in LABELS:
        spec, ref = manifest["tasks"][task], refs["tasks"][task]
        item, tf = versions["tasks"][task], catalog["tasks"][task]
        splits, val = _splits(tv1, task, spec, ref, audit["tasks"][task])
        _check(_sha(tv1 / "models" / f"{task}_tfidf.joblib") == tf["tfidf_sha256"]
               and audit["tasks"][task]["train_only_vocabulary_and_idf_match"] is True,
               f"{task}: TF-IDF khác B1.")
        nfiles = _model(tv2, task, dataset, spec, item, c1["tasks"][task])
        selected = [r for r in rows if r["task"] == task]
        _check(len(selected) == ref["reload_matches"] == 10 and [r["id"] for r in selected] == ref["chosen_ids"],
               f"{task}: sai danh sách C3.")
        for row in selected:
            label, length = val.get(row["id"], (None, 0))
            _check(row["true"] == label and 1 <= length <= 500 and row["uri"] == item["uri"]
                   and row["model_id"] == item["model_id"] and row["before"] == row["after"] in ("0", "1")
                   and row["match"] == "True", f"{task}: sai nhãn nguồn, độ dài, phiên bản hoặc kết quả C3.")
        tasks[task] = dict(raw_n=spec["raw_n"], clean_n=spec["clean_n"], labels=LABELS[task], splits=splits,
                           model_id=item["model_id"], uri=item["uri"], model_files_verified=nfiles,
                           c3_matches=len(selected), tfidf_features=tf["n_features"])
    return dict(dataset_id=dataset, versions={t: v["model_id"] for t, v in tasks.items()}, tasks=tasks,
                c3_matches=sum(v["c3_matches"] for v in tasks.values()), test_opened=False, excluded=["D3", "D5"])


def verify_data(tv1: Path, tv2: Path) -> dict:
    """Trả số tổng hợp. Không ghi tệp, không gửi dữ liệu hay đọc D3/D5 mô phỏng."""
    try:
        return _verify(Path(tv1), Path(tv2))
    except OSError as exc:
        raise ValueError(f"Không đọc được tệp {Path(exc.filename).name if exc.filename else 'TV1/TV2'}.") from None
    except (KeyError, TypeError, csv.Error, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"Thiếu trường hoặc sai định dạng hồ sơ TV1/TV2 ({type(exc).__name__}).") from None
