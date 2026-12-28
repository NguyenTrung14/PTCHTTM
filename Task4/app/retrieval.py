"""Tra cứu cục bộ. Chỉ chạy lệnh tạo chỉ mục với tệp TV1 đã xác minh."""

import hashlib
import html
import io
import json
import math
import os
import re
import unicodedata
from importlib.metadata import version as installed
from pathlib import Path
from threading import Lock

from app.sources import TASKS, asset_path, data_path, read_approved

LINK = re.compile(r"(?<!\w)(?:(?:https?://|www\.)[^\s<>]+|url\b)", re.I)
HANDLE = re.compile(r"(?<![\w@])@[\w]+", re.UNICODE)
TAIL = ".,!?;:)]}'\"…"


class MissingInputs(FileNotFoundError):
    """Chỉ liệt kê tên tệp theo hợp đồng, không chứa văn bản của mẫu."""


def normalize(text: str) -> str:
    """Cùng quy tắc tv1-v1 trong src/preprocess.py của TV1 và bundle.py của TV2."""
    def url(match):
        token = match.group(0)
        return "url" + token[len(token.rstrip(TAIL)):]

    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return " ".join(HANDLE.sub("@user", LINK.sub(url, text)).split())


def _tv1() -> Path:
    if not os.getenv("TV1_ROOT"):
        raise MissingInputs("TV1_ROOT trỏ tới thư mục smart-spam-filter")
    return Path(os.environ["TV1_ROOT"]).resolve()


def _open_store(path: Path):
    # Không nạp Chroma hay tải embedding khi chỉ chạy /predict.
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(path.resolve()), settings=Settings(anonymized_telemetry=False)
    )


def _vectorizer(task: str):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.utils.validation import check_is_fitted

    if task not in TASKS:
        raise ValueError("Tác vụ không hợp lệ")
    models = _tv1() / "models"
    catalog = json.loads((models / "catalog.json").read_text(encoding="utf-8-sig"))
    entry = catalog["tasks"][task]
    raw = (models / f"{task}_tfidf.joblib").read_bytes()
    # Mã phiên bản và đối tượng phải xuất phát từ chính xác cùng một tệp.
    version = hashlib.sha256(raw).hexdigest()
    if version != entry["tfidf_sha256"]:
        raise ValueError("TF-IDF lệch mã SHA-256 do TV1 bàn giao")
    if os.getenv("TV2_ROOT"):
        reference = Path(os.environ["TV2_ROOT"]) / "evidence/B1/catalog.json"
        tv2 = json.loads(reference.read_text(encoding="utf-8-sig"))
        if (tv2["dataset_id"] != catalog["dataset_id"]
                or tv2["tasks"][task]["tfidf_sha256"] != version):
            raise ValueError("Biên bản B1 của TV2 không khớp TV1")
    if installed("scikit-learn") != catalog["environment"]["libraries"]["scikit-learn"]:
        raise ValueError("Dùng đúng phiên bản scikit-learn của TV1")
    model = joblib.load(io.BytesIO(raw))
    if not isinstance(model, TfidfVectorizer):
        raise ValueError("TV1 cần cung cấp TfidfVectorizer đã fit")
    check_is_fitted(model)
    if len(model.vocabulary_) != entry["n_features"]:
        raise ValueError("Số chiều TF-IDF không khớp biên bản TV1")
    return model, version


def _catalog(assets: Path, task: str, version: str):
    approved = read_approved(assets)
    rows = {k: normalize(v["text"]) for k, v in approved.items() if v["task"] == task}
    # Đổi mẫu được duyệt hoặc đổi TF-IDF thì kho cũ không còn khớp.
    payload = json.dumps([version, sorted(rows.items())], ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return rows, f"tv3_{task}_{digest}"


def _create(store, name):
    return store.create_collection(
        name=name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


def build(data_dir: Path, assets_dir: Path) -> dict[str, int]:
    """Dựng lại hai kho riêng của TV3, theo lô nhỏ để hạn chế RAM."""
    if not (assets_dir / "approved.jsonl").is_file():
        raise MissingInputs("approved.jsonl")
    _tv1()
    with _open_store(data_dir / "chroma") as store:
        return _index(store, assets_dir)


def _index(store, assets_dir: Path) -> dict[str, int]:
    counts = {}
    for task in TASKS:
        encoder, version = _vectorizer(task)
        rows, name = _catalog(assets_dir, task, version)
        owned = re.compile("tv3_" + task + "_[0-9a-f]{64}")
        previous = [c.name for c in store.list_collections() if owned.fullmatch(c.name)]
        if name in previous:
            store.delete_collection(name)
        collection = _create(store, name)
        ids = sorted(rows)
        for i in range(0, len(ids), 8):
            batch = ids[i:i + 8]
            matrix = encoder.transform([rows[key] for key in batch])
            if (matrix.indptr[1:] == matrix.indptr[:-1]).any():
                raise ValueError("Có mẫu không chứa từ trong từ vựng TF-IDF")
            collection.add(
                ids=batch,
                embeddings=matrix.toarray().astype("float32"),
                metadatas=[{"task": task, "version": version} for _ in batch],
            )
        counts[task] = collection.count()
        if counts[task] != len(ids):
            raise RuntimeError("Kho chưa đủ mẫu đã duyệt")
        for old in previous:
            if old != name:
                store.delete_collection(old)
    return counts


class Retrieval:
    def __init__(self, data_dir: Path, assets_dir: Path):
        self.path = data_dir / "chroma"
        self.assets = assets_dir
        self.store = None
        self.lock = Lock()

    def close(self):
        with self.lock:
            if self.store is not None:
                self.store.close()
                self.store = None

    def nearest(self, task: str, text: str) -> dict | None:
        if task not in TASKS or not self.path.is_dir():
            return None
        try:
            with self.lock:
                encoder, version = _vectorizer(task)
                rows, name = _catalog(self.assets, task, version)
                if self.store is None:
                    self.store = _open_store(self.path)
                collection = self.store.get_collection(name, embedding_function=None)
                if not rows or collection.count() != len(rows):
                    return None
                if collection.configuration_json["hnsw"]["space"] != "cosine":
                    return None
                vector = encoder.transform([normalize(text)])
                if vector.nnz == 0:
                    return None  # Cosine không xác định khi vector bằng 0.
                result = collection.query(
                    query_embeddings=vector.toarray().astype("float32"),
                    n_results=1,
                    where={"$and": [{"task": task}, {"version": version}]},
                    include=["distances", "metadatas"],
                )
                key = result["ids"][0][0]
                distance = float(result["distances"][0][0])
                if key not in rows or not math.isfinite(distance):
                    return None
                if result["metadatas"][0][0] != {"task": task, "version": version}:
                    return None
                return {"sample_id": key, "task": task, "distance": distance, "version": version}
        except Exception:
            # Kho phụ trợ có thể vắng, bị khóa, hỏng hoặc lệch phiên bản.
            # Không in ngoại lệ của thư viện vì nó có thể chứa văn bản.
            return None


if __name__ == "__main__":
    try:
        totals = build(data_path(), asset_path())
    except MissingInputs as exc:
        raise SystemExit(f"Cần TV1 bàn giao {exc}") from None
    except Exception as exc:
        raise SystemExit(
            f"Không tạo được chỉ mục ({type(exc).__name__}). "
            "Kiểm tra tệp TV1 và quyền ghi theo reports/TV3/TRA_CUU.md."
        ) from None
    for task, total in totals.items():
        print(f"{task}: {total} mẫu đã lập chỉ mục")
