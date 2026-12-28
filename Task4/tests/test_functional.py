"""Các ca D4 cần đầu vào đã xác nhận. Dùng SQLite tạm tách khỏi demo."""
import json
import os
import secrets
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app import team
from app.sources import asset_path, read_approved, IDENTIFIER


def specs():
    path = asset_path() / "functional.json"
    if not path.is_file():
        pytest.skip("Chờ functional.json và mẫu thật để đối chiếu.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    assets = asset_path()
    if not (assets / "models.json").exists():
        if not os.getenv("TV3_LOADER"):
            pytest.skip("Chờ hai bộ lọc thật TV2.")
    # Khóa chỉ tồn tại trong phiên kiểm thử.
    with pytest.MonkeyPatch.context() as env:
        headers = {}
        for role in ("admin", "reviewer"):
            key = secrets.token_urlsafe(32)
            env.setenv(f"TV3_{role.upper()}_TOKEN", key)
            headers[role] = {"X-Admin-Token": key}
        app = create_app(tmp_path_factory.mktemp("functional"), assets)
        with TestClient(app) as client:
            assert client.get("/health").json()["ready"], "Kiểm tra gói mô hình và bộ nạp TV2"
            yield client, headers


def known_prediction(loaded, key, expected):
    client, _ = loaded
    if team.enabled():
        text = team.samples()[team.CASES[key]]
    else:
        sample_id = specs().get(key)
        if not sample_id:
            pytest.skip("Chưa có mã mẫu được xác nhận cho " + key)
        text = read_approved(asset_path())[sample_id]["text"]
    result = client.post("/predict", json={"text": text})
    assert result.status_code == 200
    msg = result.json()
    assert set(msg) == {"message_id", "spam", "offensive", "spam_version", "offensive_version"}
    assert UUID(msg["message_id"])
    assert (msg["spam"], msg["offensive"]) == expected
    health = client.get("/health").json()
    assert all(msg[t+"_version"] == health[t]["version"] for t in ("spam", "offensive"))
    return msg


def test_no_flags(loaded):
    known_prediction(loaded, "no_flags", (False, False))


def test_spam_only(loaded):
    known_prediction(loaded, "spam_only", (True, False))


def test_offensive_only(loaded):
    known_prediction(loaded, "offensive_only", (False, True))


def test_both(loaded):
    known_prediction(loaded, "both", (True, True))


def boundary(size):
    if size == 500 and team.enabled():
        return team.boundary500()
    path = asset_path() / "boundaries.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if (entry["approved"] is True and entry["anonymized"] is True
                    and IDENTIFIER.fullmatch(entry["source_ref"])
                    and len(entry["text"].strip()) == size):
                return entry["text"]
    pytest.skip(f"Chờ tin thật đúng {size} ký tự sau strip trong boundaries.jsonl.")


def test_boundary_500(loaded):
    client, _ = loaded
    res = client.post("/predict", json={"text": boundary(500)})
    assert res.status_code == 200 and set(res.json()) == {
        "message_id", "spam", "offensive", "spam_version", "offensive_version"}


def test_boundary_501(empty):
    res = empty.post("/predict", json={"text": boundary(501)})
    assert res.status_code == 422


def test_single_correction(loaded):
    """Đối chiếu lỗi C3 với nhãn gốc OLID. Chỉ thử đề xuất trong SQLite tạm."""
    if not team.enabled():
        pytest.skip("Cần dữ liệu gốc TV1 và C3 để kiểm tra nhãn OLID.")
    key = "olid-99294"
    text = team.samples()[key]
    source = team.source("offensive")[key]
    assert source["label"] == "0" and source["text"] == text
    client, keys = loaded
    admin = keys["admin"]
    original = client.post("/predict", json={"text": text}).json()
    assert original["offensive"] is True
    assert client.post("/lookup", headers=admin, json={"task": "offensive", "text": text}).json() == {"match": None}
    body = dict(message_id=original["message_id"], task="offensive", proposed=bool(int(source["label"])))
    before = client.get("/stats", headers=admin).json()
    proposal = client.post("/feedback", headers=admin, json=body)
    assert proposal.status_code == 200
    saved = proposal.json()
    assert saved["task"] == "offensive" and saved["original"] is True and saved["proposed"] is False
    assert saved["status"] == "pending" and saved["version"] == original["offensive_version"]
    assert saved["sample_id"] is None
    assert client.post("/feedback", headers=admin, json=body).status_code == 409
    assert client.get("/feedback", headers=keys["reviewer"]).json() == [saved]
    after = client.get("/messages", headers=admin).json()[0]
    assert all(original[k] == after[k] for k in original)
    assert client.get("/stats", headers=admin).json() == before
    assert list(client.app.state.store.exportable({})) == []


def test_review_replay(loaded):
    case = specs().get("correction")
    if not case:
        pytest.skip("Cần bản ghi sửa nhãn thật được phép đối chiếu.")
    client, keys = loaded
    admin = keys["admin"]
    sample = read_approved(asset_path())[case["sample_id"]]
    task = sample["task"]
    assert case["decision"] in ("approved", "rejected")
    assert type(case["proposed"]) is bool
    uri = "/samples/" + sample["sample_id"]
    original = client.post(uri+"/predict", headers=admin).json()
    assert original[task] != case["proposed"]
    lookup = client.post(uri+"/lookup", headers=admin,
                         json={"task": task, "message_id": original["message_id"]})
    assert lookup.json() == {"match": None}  # Kho tạm không có chỉ mục.
    body = dict(task=task, proposed=case["proposed"], message_id=original["message_id"])
    saved = client.post("/feedback", headers=admin, json=body).json()
    assert saved["original"] == original[task] and saved["proposed"] == case["proposed"]
    assert saved["status"] == "pending" and saved["version"] == original[task+"_version"]
    assert client.post("/feedback", headers=admin, json=body).status_code == 409
    review = "/feedback/" + saved["feedback_id"] + "/review"
    decision = {"decision": case["decision"]}
    assert client.post(review, headers=admin, json=decision).status_code == 403
    assert client.post(review, headers=keys["reviewer"], json=decision).json()["status"] == case["decision"]
    assert client.post(review, headers=keys["reviewer"], json=decision).status_code == 409
    after = client.get("/messages", headers=admin).json()[0]
    assert all(original[k] == after[k] for k in original)
    exported = list(client.app.state.store.exportable(read_approved(asset_path())))
    assert len(exported) == int(case["decision"] == "approved")
    if exported:
        assert exported[0]["source_ref"] == sample["source_ref"] and "text" not in exported[0]


def test_reload(loaded):
    client, keys = loaded

    def stats():
        return client.get("/stats", headers=keys["admin"]).json()

    before = stats()
    known_prediction(loaded, "both", (True, True))
    after = stats()
    assert all(after[k] == before[k]+1 for k in ("total", "spam", "offensive", "both"))
    assert stats() == after == stats()
