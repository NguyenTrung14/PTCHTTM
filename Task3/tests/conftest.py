import secrets

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.uci import archive, rows


@pytest.fixture
def keys(monkeypatch):
    tokens = {}
    for role in ("admin", "reviewer"):
        token = secrets.token_urlsafe(32)
        monkeypatch.setenv(f"TV3_{role.upper()}_TOKEN", token)
        tokens[role] = {"X-Admin-Token": token}
    return tokens


@pytest.fixture
def empty(tmp_path, keys):
    # Không nạp mô hình của nhóm khi kiểm tra trường hợp thiếu mô hình.
    with TestClient(create_app(tmp_path, tmp_path / "assets", loader="")) as client:
        yield client


@pytest.fixture(scope="session")
def uci():
    path = archive()
    if not path.is_file():
        pytest.skip("Cần bản UCI gốc. Chạy python -m app.uci một lần.")
    return {i: text for i, _, text in rows(path.read_bytes())}
