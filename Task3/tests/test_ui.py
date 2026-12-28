"""Kiểm tra màn hình bằng Streamlit thật, không gửi tin hoặc thay đổi SQLite."""

import os
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest
from streamlit.testing.v1 import AppTest


UI = Path(__file__).resolve().parents[1] / "app" / "ui.py"


def start():
    page = AppTest.from_file(str(UI), default_timeout=25).run()
    assert not page.exception
    assert page.title[0].value == "Kiểm tra tin"
    assert page.text_area[0].value == ""
    return page


def test_api_unreachable(monkeypatch):
    # Giữ một cổng TCP không lắng nghe. Không giả lập phản hồi từ máy chủ.
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        monkeypatch.setenv("TV3_API", f"http://127.0.0.1:{port.getsockname()[1]}")
        page = start()
        assert any(item.value == "Mất kết nối API" for item in page.sidebar.warning)
        assert next(b for b in page.button if b.label == "Kiểm tra").disabled
        assert not page.metric


@pytest.fixture
def endpoint():
    endpoint = os.getenv("TV3_API", "").rstrip("/")
    if not endpoint:
        pytest.skip("Đặt TV3_API trỏ đến máy chủ thử đang chạy để đối chiếu /health.")
    address = urlsplit(endpoint)
    assert address.scheme == "http" and address.username is None
    assert address.hostname in {"127.0.0.1", "localhost", "::1"} or endpoint == "http://api:8000"
    return endpoint


def test_live_health_and_guest_access(endpoint):
    response = httpx.get(endpoint + "/health", trust_env=False)
    response.raise_for_status()
    health = response.json()
    page = start()
    assert next(b for b in page.button if b.label == "Kiểm tra").disabled == (not health["ready"])
    for task, label in (("spam", "Tin rác"), ("offensive", "Xúc phạm")):
        if health[task]["ready"]:
            assert any(t.value == health[task]["version"] for t in page.sidebar.text)
        else:
            assert any(t.value == label + " · Chưa sẵn sàng" for t in page.sidebar.warning)
    for name in ("Thống kê", "Tra mẫu và đề xuất", "Duyệt phản hồi"):
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception
        assert page.title[0].value == name
        assert any("Đăng nhập" in t.value for t in page.info)
        assert not page.metric and not page.dataframe


@pytest.mark.parametrize("variable,role", [
    ("TV3_ADMIN_TOKEN", "Quản trị viên"),
    ("TV3_REVIEWER_TOKEN", "Người duyệt"),
], ids=["admin", "reviewer"])
def test_live_statistics_and_logout(endpoint, variable, role):
    if not os.getenv(variable):
        pytest.skip("Chưa cấu hình khóa của vai trò cần kiểm tra.")
    page = start()
    page.sidebar.text_input[0].input(os.environ[variable])
    next(b for b in page.sidebar.button if b.label == "Đăng nhập").click().run()
    assert not page.exception
    assert any(t.value == role for t in page.sidebar.text)
    page.sidebar.radio[0].set_value("Thống kê").run()
    assert not page.exception
    actual = [m.value for m in page.metric]
    stats = httpx.get(endpoint + "/stats", trust_env=False,
                      headers={"X-Admin-Token": os.environ[variable]}).json()
    assert actual == [str(stats[k]) for k in ("total", "spam", "offensive", "both")]
    page.run()
    assert [m.value for m in page.metric] == actual
    for name in ("Tra mẫu và đề xuất", "Duyệt phản hồi"):
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception and not page.error
        assert page.title[0].value == name
    if variable == "TV3_ADMIN_TOKEN":
        assert all(b.label not in {"Chấp nhận", "Từ chối"} for b in page.button)
    next(b for b in page.sidebar.button if b.label == "Đăng xuất").click().run()
    assert not page.exception
    assert "token" not in page.session_state
    assert not page.metric and not page.dataframe
