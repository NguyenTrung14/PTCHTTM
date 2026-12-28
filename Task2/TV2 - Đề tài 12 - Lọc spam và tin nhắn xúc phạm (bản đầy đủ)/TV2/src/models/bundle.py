"""Bộ nạp đóng gói độc lập. Không kết nối mạng hay đọc kho văn bản."""
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata

TOKEN = r"(?u)@user\b|\w+(?:['’]\w+)*|[^\w\s]"
LINK = re.compile(r"(?<!\w)(?:(?:https?://|www\.)[^\s<>]+|url\b)", re.I)
HANDLE = re.compile(r"(?<![\w@])@[\w]+", re.UNICODE)
TAIL = ".,!?;:)]}'\"…"


def normalize(text):
    """Đồng bộ với TV1 src/preprocess.py, tv1-v1. Đầu vào dịch vụ chỉ chuẩn hóa một lần."""
    def url(match):
        s = match.group(0)
        return "url" + s[len(s.rstrip(TAIL)):]
    s = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return " ".join(HANDLE.sub("@user", LINK.sub(url, s)).split())


def validate(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise ValueError("Cần chuỗi dài 1–500 ký tự sau khi bỏ khoảng trắng hai đầu.")
    clean = normalize(text.strip())
    if not clean:
        raise ValueError("Tin rỗng sau chuẩn hóa.")
    return clean


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(folder, config):
    folder = Path(folder)
    ignore = {"config.json", "history.json", "metrics.json", "predictions.csv"}
    files = {f.relative_to(folder).as_posix(): sha(f) for f in sorted(folder.rglob("*"))
             if f.is_file() and f.relative_to(folder).as_posix() not in ignore}
    cfg = dict(config, files=files)
    if not cfg.get("model_id"):
        key = json.dumps(cfg, sort_keys=True).encode()
        cfg["model_id"] = cfg["model"] + "-" + hashlib.sha256(key).hexdigest()[:16]
    write(folder / "config.json", cfg)
    return cfg


def ids(text, vocab, limit):
    return [vocab.get(word, 1) for word in re.findall(TOKEN, text)[:limit]] or [1]


def make_gru(cfg, n):
    import torch
    from torch import nn

    class BiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n, cfg["embedding"], padding_idx=0)
            self.gru = nn.GRU(cfg["embedding"], cfg["hidden"], bidirectional=True,
                              batch_first=True)
            self.drop = nn.Dropout(cfg["dropout"])
            self.head = nn.Linear(2 * cfg["hidden"], 2)

        def forward(self, tokens, lengths):
            # Padding không làm thay đổi trạng thái cuối của chiều ngược.
            seq = nn.utils.rnn.pack_padded_sequence(self.emb(tokens), lengths.cpu(),
                                                     batch_first=True, enforce_sorted=False)
            _, h = self.gru(seq)
            return self.head(self.drop(torch.cat([h[-2], h[-1]], dim=1)))

    return BiGRU()


def load_bundle(path):
    """Nhận thư mục tin cậy. Hàm trả về chỉ nhận tin đã chuẩn hóa như ở B1."""
    path = Path(path)
    cfg = read(path / "config.json")
    name = cfg["model"]
    for key, checksum in cfg["files"].items():
        if not (path / key).resolve().is_relative_to(path.resolve()) or sha(path / key) != checksum:
            raise ValueError("Sai tệp trong gói mô hình")
    if name in ("svm", "rf"):
        import joblib
        tf = joblib.load(path / "tfidf.joblib")
        net = joblib.load(path / "model.joblib")
        if net.classes_.tolist() != [0, 1] or net.n_features_in_ != len(tf.vocabulary_):
            raise ValueError("Sai thứ tự nhãn hoặc kích thước TF-IDF")

        def run(text):
            return int(net.predict(tf.transform([text]))[0])

    elif name in ("bi_gru", "distilbert"):
        import torch
        limit = cfg["max_length"]
        if name == "bi_gru":
            from safetensors.torch import load_file
            vocab = read(path / "vocab.json")
            net = make_gru(cfg, len(vocab))
            net.load_state_dict(load_file(str(path / "weights.safetensors")))
            net.eval()

            @torch.inference_mode()
            def run(text):
                sequence = ids(text, vocab, limit)
                return int(net(torch.tensor([sequence]), torch.tensor([len(sequence)])).argmax(-1).item())
        else:
            from transformers import AutoTokenizer, DistilBertForSequenceClassification
            tok = AutoTokenizer.from_pretrained(path / "hf", local_files_only=True)
            net = DistilBertForSequenceClassification.from_pretrained(
                path / "hf", local_files_only=True, use_safetensors=True).eval()

            @torch.inference_mode()
            def run(text):
                x = tok(text, truncation=True, max_length=limit, return_tensors="pt",
                        return_token_type_ids=False)
                return int(net(**x).logits.argmax(-1).item())
    else:
        raise ValueError("Kiến trúc không hỗ trợ")
    return run, cfg["model_id"]
