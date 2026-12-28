"""Không chèn bản ghi minh họa. Các yêu cầu hỏng chỉ kiểm tra giao thức."""
from app.sources import valid_length


def test_limits():
    # Kiểm tra các số trong đặc tả, không tạo chuỗi thay cho tin thật.
    assert not valid_length(0) and valid_length(1)
    assert valid_length(500) and not valid_length(501)


def test_empty_text(empty):
    for text in ("", " \t\n "):
        assert empty.post("/predict", json={"text": text}).status_code == 422


def test_malformed(empty):
    for obj in ({}, {"text": None}, {"text": []}, {"text": {}}, {"text": False},
                {"text": 0}, {"text": "", "spam": True}):
        res = empty.post("/predict", json=obj)
        assert res.status_code == 422 and set(res.json()) == {"detail"}


def test_too_long_and_hidden(empty, uci):
    text = uci[1086]
    assert len(text.strip()) == 910
    res = empty.post("/predict", json={"text": text})
    assert res.status_code == 422
    assert text not in res.text
    assert empty.post("/predict", json={"text": uci[2], "spam": True}).status_code == 422
    assert empty.app.state.store.stats()["total"] == 0


def test_missing_models(empty, uci):
    info = empty.get("/health").json()
    assert info["ready"] is False
    for task in ("spam", "offensive"):
        assert info[task] == {"ready": False, "version": None}
    for i in (2, 3):
        response = empty.post("/predict", json={"text": uci[i]})
        assert response.status_code == 503 and set(response.json()) == {"detail"}
        assert uci[i] not in response.text
    assert empty.app.state.store.stats()["total"] == 0


def test_access_and_store(empty, keys):
    for path in ("/messages", "/feedback", "/stats", "/samples"):
        assert empty.get(path).status_code == 403
    for role, token in keys.items():
        assert empty.get("/stats", headers=token).json() == {
            "role": role, "total": 0, "spam": 0, "offensive": 0, "both": 0}
        assert empty.get("/messages", headers=token).json() == []
        assert empty.get("/feedback", headers=token).json() == []
    assert empty.get("/samples", headers=keys["admin"]).status_code == 503
    assert empty.post("/feedback", json={}).status_code == 403
    with empty.app.state.store.connection() as db:
        for table in ("messages", "feedback"):
            columns = {row[1] for row in db.execute("PRAGMA table_info("+table+")")}
            assert "text" not in columns
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_lookup_without_assets(empty, keys, uci):
    for task in ("spam", "offensive"):
        res = empty.post("/lookup", json={"task": task, "text": uci[2]}, headers=keys["admin"])
        assert res.status_code == 200 and res.json() == {"match": None}


def test_metrics(empty, uci):
    text = uci[2]
    empty.post("/predict", json={"text": text})
    empty.get("/health")
    metrics = empty.get("/metrics").text
    assert 'tv3_requests_total{' in metrics and 'route="/predict"' in metrics
    assert 'tv3_errors_total{' in metrics and 'status="503"' in metrics
    assert "tv3_request_seconds_bucket{" in metrics
    assert "message_id=" not in metrics and text not in metrics
