"""Ba ca D3 chỉ dùng bộ mã và đáp án TV1 đã bàn giao."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from app.retrieval import Retrieval, _catalog, _create, _open_store, _vectorizer, build, normalize
from app.sources import TASKS, asset_path, read_approved


def test_real_vectorizers():
    """Biến đổi hai mẫu validation thật trong RAM. Không tạo điểm trong ChromaDB."""
    if not os.getenv("TV1_ROOT"):
        pytest.skip("Chưa đặt TV1_ROOT cho bộ TF-IDF đã huấn luyện")
    root = Path(os.environ["TV1_ROOT"])
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8-sig"))
    catalog = json.loads((root / "models/catalog.json").read_text(encoding="utf-8-sig"))
    assert manifest["dataset_id"] == catalog["dataset_id"]
    # Mã đầu tiên của từng tác vụ trong TV2/evidence/reload_validation.csv.
    for task, key in (("spam", "sms-00820"), ("offensive", "olid-70706")):
        data = (root / f"data/splits/{task}_validation.csv").read_bytes()
        expected = manifest["tasks"][task]["splits"]["validation"]["sha256"]
        assert hashlib.sha256(data).hexdigest() == expected
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        text = next((row["text"] for row in rows if row["id"] == key), None)
        if not text or normalize(text) != text:
            pytest.fail(f"Thiếu mẫu hoặc lệch chuẩn hóa cho {key}", pytrace=False)
        encoder, version = _vectorizer(task)
        assert version == catalog["tasks"][task]["tfidf_sha256"]
        vector = encoder.transform([normalize(text)])
        assert vector.shape == (1, catalog["tasks"][task]["n_features"])
        assert vector.nnz > 0


def test_offline_chroma_setup(tmp_path):
    """Kiểm tra thư viện và cấu hình cục bộ, không tính vào ba ca của TV1."""
    path = tmp_path / "chroma"
    with _open_store(path) as store:
        for task in TASKS:
            _create(store, task)
    with _open_store(path) as reopened:
        assert {col.name for col in reopened.list_collections()} == set(TASKS)
        for task in TASKS:
            col = reopened.get_collection(task, embedding_function=None)
            assert col.count() == 0
            assert col.configuration_json["hnsw"]["space"] == "cosine"


@pytest.fixture(scope="module")
def tv1(tmp_path_factory):
    assets = asset_path()
    cases = assets / "lookup_cases.json"
    required = [cases, assets / "approved.jsonl"]
    missing = [f.name for f in required if not f.is_file()]
    if not os.getenv("TV1_ROOT"):
        missing.append("TV1_ROOT")
    if missing:
        pytest.skip("Chờ TV1 bàn giao " + ", ".join(missing))
    data = tmp_path_factory.mktemp("d3")
    try:
        specs = json.loads(cases.read_text(encoding="utf-8-sig"))
        entries = read_approved(assets)
        counts = build(data, assets)
    except Exception as exc:
        pytest.fail(f"Không nạp được bộ D3 ({type(exc).__name__})", pytrace=False)
    assert all(counts.values()), "Cần mẫu đã duyệt cho cả hai tác vụ"
    service = Retrieval(data, assets)
    yield service, entries, specs
    service.close()


def _case(tv1, name):
    service, entries, specs = tv1
    spec = specs[name]
    task, query_id = spec["task"], spec["query_id"]
    assert task in TASKS and query_id in entries
    return service, entries, task, query_id, spec.get("expected_id")


def test_nearest(tv1):
    from sklearn.metrics.pairwise import cosine_distances

    service, entries, task, key, expected = _case(tv1, "nearest")
    assert entries[expected]["task"] == task
    hit = service.nearest(task, entries[key]["text"])
    assert hit is not None and hit["sample_id"] == expected and hit["task"] == task
    encoder, version = _vectorizer(task)
    pair = encoder.transform([normalize(entries[k]["text"]) for k in (key, expected)])
    assert hit["version"] == version
    assert hit["distance"] == pytest.approx(cosine_distances(pair)[0, 1], abs=1e-5)
    _, name = _catalog(service.assets, task, version)
    stored = service.store.get_collection(name, embedding_function=None).get(
        ids=[expected], include=["documents", "metadatas"]
    )
    assert stored["metadatas"] == [{"task": task, "version": version}]
    if any(stored["documents"] or []):
        pytest.fail("ChromaDB có văn bản gốc", pytrace=False)


def test_cross_task(tv1):
    service, entries, task, key, expected = _case(tv1, "cross_task")
    # Mẫu truy vấn nằm trong kho kia. Nếu trộn kho, chính nó có thể được trả về.
    assert entries[key]["task"] != task and entries[expected]["task"] == task
    hit = service.nearest(task, entries[key]["text"])
    assert hit is not None and hit["sample_id"] == expected
    assert hit["task"] == task and hit["sample_id"] != key


def test_empty_case(tv1, tmp_path):
    service, entries, task, key, _ = _case(tv1, "empty")
    # Đối chứng bằng kho đầy trước khi mở một kho rỗng riêng cho chính truy vấn đó.
    control = service.nearest(task, entries[key]["text"])
    assert control is not None
    _, name = _catalog(service.assets, task, control["version"])
    with _open_store(tmp_path / "chroma") as store:
        empty = _create(store, name)
        assert empty.count() == 0
        isolated = Retrieval(tmp_path, service.assets)
        try:
            result = isolated.nearest(task, entries[key]["text"])
            assert isolated.store is not None and result is None
            assert empty.count() == 0
        finally:
            isolated.close()
