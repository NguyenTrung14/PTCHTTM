"""B2. Chạy riêng từng kiến trúc và tác vụ. Chỉ train và validation của TV1."""
import argparse
from collections import Counter
import csv
import gc
from importlib.metadata import version
import os
from pathlib import Path
import platform
import random
import re
import shutil
import time
from datetime import datetime, timezone

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save_file
from .bundle import TOKEN, ids, load_bundle, make_gru, read, seal, sha, write
from ..evaluation.data import LABELS, load
from ..evaluation.metrics import scores, latency

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/training.json"


def machine():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as h:
            cpu = winreg.QueryValueEx(h, "ProcessorNameString")[0].strip()
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), os=platform.platform(),
                python=platform.python_version(), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                packages={s: version(s) for s in ["torch", "numpy", "scikit-learn", "joblib",
                                                  "transformers", "safetensors", "tokenizers"]})


def base_model(cfg, local):
    if local is None:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(cfg["base"], revision=cfg["revision"],
                                        allow_patterns=list(cfg["pretrained"])))
    for name, checksum in cfg["pretrained"].items():
        if sha(local / name) != checksum:
            raise ValueError(f"Sai phiên bản DistilBERT đầu vào, kiểm tra {name}")
    return local


def vocabulary(train, limit):
    freq = Counter(word for row in train for word in re.findall(TOKEN, row["text"]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in freq.most_common(limit - 2):
        vocab[word] = len(vocab)
    return vocab


def batches(xs, y, batch, shuffle):
    order = torch.randperm(len(xs)).tolist() if shuffle else range(len(xs))
    for i in range(0, len(order), batch):
        ix = order[i:i + batch]
        seq = [xs[k] for k in ix]
        yield (pad_sequence(seq, batch_first=True, padding_value=0),
               torch.tensor([len(s) for s in seq]), torch.tensor([y[k] for k in ix]))


def fit(train, val, cfg, out, base=None, device="auto", smoke=False):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    hf = cfg["model"] == "distilbert"
    amp = hf and device == "cuda"
    cfg.update(device=device, mixed_precision=amp, optimizer="AdamW", clipping=1.0,
               objective="cross_entropy", normalization="tv1-v1", train_size=len(train),
               validation_size=len(val), pooling="CLS" if hf else "last forward + backward")
    limit = cfg["max_length"]
    if hf:
        from transformers import AutoTokenizer, DistilBertForSequenceClassification
        original = base_model(cfg, base)
        tok = AutoTokenizer.from_pretrained(original, local_files_only=True)
        net = DistilBertForSequenceClassification.from_pretrained(
            original, num_labels=2, local_files_only=True, use_safetensors=True,
            label2id=cfg["labels"], id2label={v:k for k, v in cfg["labels"].items()})
        if tok.pad_token_id != 0:
            raise ValueError("Tokenizer khác với bản có PAD=0")
        tok.save_pretrained(out / "hf")

        def encode(rows):
            tokenized = tok([r["text"] for r in rows], truncation=True, max_length=limit,
                            return_attention_mask=False, return_token_type_ids=False)
            return [torch.tensor(s) for s in tokenized["input_ids"]]
    else:
        vocab = vocabulary(train, cfg["vocab_limit"])
        write(out / "vocab.json", vocab)
        net = make_gru(cfg, len(vocab))

        def encode(rows):
            return [torch.tensor(ids(r["text"], vocab, limit)) for r in rows]

    net.to(device)
    tx, ty = encode(train), [r["label"] for r in train]
    vx, vy = encode(val), [r["label"] for r in val]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Giảm tuyến tính tốc độ học khi tinh chỉnh. Bi-GRU dùng tốc độ cố định.
    size = cfg["batch_size"]
    steps = cfg["epochs"] * ((len(train) + size - 1) // size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: max(0., 1 - n / steps) if hf else 1.)
    cfg["lr_policy"] = "linear" if hf else "constant"

    def logits(x, lengths):
        x = x.to(device)
        if hf:
            return net(input_ids=x, attention_mask=(x != 0).long()).logits
        return net(x, lengths)

    history, best, bad = [], -1., 0
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        net.train()
        loss_total = torch.zeros((), device=device)
        for x, lengths, y in batches(tx, ty, size, True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                loss = nn.functional.cross_entropy(logits(x, lengths), y.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clipping"])
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
            loss_total += loss.detach() * len(y)
            if smoke:
                info = dict(mode="smoke", n=len(y), loss=loss.item(), device=device,
                            task=cfg["task"], model=cfg["model"], seed=seed, dataset_id=cfg["dataset_id"])
                write(out / "smoke.json", info)
                print(info, flush=True)
                return
        net.eval()
        with torch.inference_mode():
            pred = [p for x, lengths, _ in batches(vx, vy, size, False)
                    for p in logits(x, lengths).argmax(-1).cpu().tolist()]
        metric = scores(vy, pred)
        improved = metric["macro_f1"] > best
        if improved:
            best, bad = metric["macro_f1"], 0
            cfg["best_epoch"] = epoch
            if hf:
                net.save_pretrained(out / "hf", safe_serialization=True)
            else:
                save_file(net.state_dict(), str(out / "weights.safetensors"))
        else:
            bad += 1
        # Giữ checkpoint tốt nhất và cập nhật nhật ký sau từng epoch.
        event = dict(epoch=epoch, train_loss=loss_total.item()/len(tx), validation=metric,
                     best=improved, seconds=time.perf_counter()-t0)
        history.append(event)
        write(out / "history.json", history)
        print(cfg["task"], cfg["model"], epoch, event, flush=True)
        if bad >= cfg["patience"]:
            break
    seal(out, cfg)


def measure(folder, val, environment):
    """Đo từ lúc nhận chuỗi đã chuẩn hóa cho tới khi có nhãn nguyên. Đồng bộ CPU."""
    torch.set_num_threads(1)
    config = read(folder / "config.json")
    fn, model_id = load_bundle(folder)
    pred = []
    def capture(text):
        pred.append(fn(text))
    with threadpool_limits(limits=1):
        p95, times = latency(capture, [r["text"] for r in val], warmup=30)
    pred = pred[30:]
    stats = scores([r["label"] for r in val], pred)
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "true", "pred", "latency_ms"])
        for row, p, ms in zip(val, pred, times, strict=True):
            writer.writerow([row["id"], row["label"], p, ms])
    keys = ["model", "task", "dataset_id", "seed", "train_sha256", "validation_sha256", "mode"]
    report = dict(**{k:config[k] for k in keys}, model_id=model_id, **stats, p95_ms=p95,
                  machine=environment["cpu"], environment=environment, split="validation",
                  warmup=30, threads=1, batch=1, device="cpu", unit="ms",
                  scope="normalized text -> encode -> classifier -> int", percentile="linear",
                  measured_at=datetime.now(timezone.utc).isoformat())
    write(folder / "metrics.json", report)
    print(model_id, stats, "p95_ms", p95, flush=True)
    return report


def run_job(tv1, task, model, folder, base=None, device="auto", smoke=False, extra=None,
            config=DEFAULT_CONFIG, batch_size=None):
    train, val, dataset = load(tv1, task)
    spec = read(tv1 / "data/manifest.json")["tasks"][task]["splits"]
    params = read(config)
    cfg = dict(**params[model], task=task, labels=LABELS[task], model=model, dataset_id=dataset,
               seed=params["seed"], train_sha256=spec["train"]["sha256"],
               validation_sha256=spec["validation"]["sha256"],
               mode="smoke" if smoke else ("trial" if extra else "main"))
    if extra:
        cfg["added_ids"] = [r["id"] for r in extra]
        train = train + extra
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("Kích thước lô phải dương")
        cfg["batch_size"] = batch_size
    folder.mkdir(parents=True, exist_ok=False)
    env = machine()
    print("Start", cfg["mode"], task, model, dataset, len(train), len(val), env, flush=True)
    fit(train, val, cfg, folder, base, device, smoke)
    if not smoke:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return measure(folder, val, env)


def package_classical(tv1, root):
    """Gói nguyên trạng bốn bộ TV1. Không học lại B1."""
    cat = read(tv1 / "models/catalog.json")
    for task in LABELS:
        load(tv1, task)
        meta = cat["tasks"][task]
        for name, spec in meta["models"].items():
            dest = root / "artifacts" / f"{task}_{name}"
            dest.mkdir(parents=True, exist_ok=False)
            for key, target, checksum in (("tfidf", "tfidf", meta["tfidf_sha256"]),
                                          (name, "model", spec["sha256"])):
                src = tv1 / "models" / f"{task}_{key}.joblib"
                if sha(src) != checksum:
                    raise ValueError("Sai phiên bản B1")
                shutil.copyfile(src, dest / (target + ".joblib"))
            seal(dest, dict(model=name, task=task, model_id=spec["version"], labels=LABELS[task],
                            seed=42, dataset_id=cat["dataset_id"], normalization="tv1-v1",
                            tfidf=cat["tfidf"], train_params=spec["train_params"], mode="main"))
            print(task, name, spec["version"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv1", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--model", choices=["classical", "bi_gru", "distilbert"], required=True)
    parser.add_argument("--task", choices=list(LABELS))
    parser.add_argument("--base", type=Path, help="Thư mục DistilBERT gốc đã tải đúng revision")
    parser.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke", action="store_true", help="Một lô, không dùng cho C1")
    args = parser.parse_args()
    if args.model == "classical":
        return package_classical(args.tv1, args.root)
    if not args.task:
        parser.error("Cần chọn --task spam hoặc offensive")
    subdir = "evidence/smoke" if args.smoke else "artifacts"
    path = args.root / subdir / f"{args.task}_{args.model}"
    run_job(args.tv1, args.task, args.model, path, args.base, args.device,
            args.smoke, config=args.config, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
