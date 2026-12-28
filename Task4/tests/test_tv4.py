"""Kiểm tra giao thức khi không có kho dữ liệu trên runner. Không giả lập mô hình."""
from app import team
from app.sources import TASKS

def test_health_offline(empty):
    response = empty.get("/health")
    assert response.status_code == 200 and not response.json()["ready"]
    assert set(response.json()) == {*TASKS, "ready"}
    assert all(response.json()[t] == {"ready": False, "version": None} for t in TASKS)
    assert response.headers["cache-control"] == "no-store"

def test_error_privacy(empty):
    result = empty.post("/predict", json={})
    assert result.status_code == 422
    assert set(result.json()) == {"detail"}
    assert empty.app.state.store.stats()["total"] == 0
    metrics = empty.get("/metrics").text
    assert 'route="/predict"' in metrics and 'status="422"' in metrics
    assert 'message_id=' not in metrics and 'text=' not in metrics

def test_contract():
    assert team.LABELS == {"spam": {"ham": 0, "spam": 1}, "offensive": {"NOT": 0, "OFF": 1}}
    assert set(team.IDS) == set(TASKS)
    assert len(set(team.CASES.values())) == 4
