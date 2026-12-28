"""AppTest với một tin thật và API thử cục bộ. Chỉ gửi một dự đoán, không gửi phản hồi."""
import os
import re
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

TASKS = {"spam": "Tin rác", "offensive": "Xúc phạm"}
COUNTS = ("total", "spam", "offensive", "both")


def require(ok, step):
    if not ok:
        raise RuntimeError(f"Chưa đạt bước {step}.")


def button(page, label):
    require(not page.exception and not page.error, "hiển thị giao diện")
    options = [b for b in page.button if b.label == label and not b.disabled]
    require(len(options) == 1, label)
    return options[0]


def displayed(page, row, health):
    """Đối chiếu nội dung thực sự hiển thị trong từng cột."""
    require(not page.exception and not page.error, "hiển thị kết quả")
    require(len(page.main.columns) == 2, "hiển thị hai cột")
    flags, versions = {}, {}
    for column, (task, label) in zip(page.main.columns, TASKS.items()):
        require(any(label in m.value for m in column.markdown), "tên cột " + task)
        positive = any(item.value == "Có cảnh báo" for item in column.warning)
        negative = any(item.value == "Không cảnh báo" for item in column.success)
        require(positive != negative, "trạng thái cảnh báo " + task)
        flags[task] = positive
        versions[task] = column.text[0].value
        require(flags[task] == row[task], "đối chiếu cờ " + task)
        require(versions[task] == row[task + "_version"] == health[task]["version"],
                "đối chiếu phiên bản " + task)
    return flags, versions


def run(sample_id: str) -> dict:
    from app.team import samples

    endpoint = os.environ.get("TV3_API", "").rstrip("/")
    require(re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", endpoint),
            "xác nhận máy chủ loopback")
    source = samples()
    require(len(source) == 20 and sample_id in source, "xác minh mã của bộ 20 tin")
    text = source[sample_id]
    require(isinstance(text, str) and 1 <= len(text.strip()) <= 500, "kiểm tra đầu vào")
    admin = os.environ["TV3_ADMIN_TOKEN"]
    reviewer = os.environ["TV3_REVIEWER_TOKEN"]
    require(admin and reviewer and admin != reviewer, "kiểm tra quyền")
    with httpx.Client(base_url=endpoint, trust_env=False, timeout=60,
                      follow_redirects=False) as api:
        def get(path, key=admin):
            response = api.get(path, headers={"X-Admin-Token": key} if key else {})
            require(response.status_code == 200, "đọc " + path)
            return response.json()

        health = get("/health", None)
        require(health["ready"] and all(health[t]["ready"] for t in TASKS), "nạp hai bộ lọc")
        before = get("/stats")
        require(before["role"] == "admin" and get("/stats", reviewer)["role"] == "reviewer",
                "kiểm tra phân quyền")
        feedback = get("/feedback", reviewer)
        page = AppTest.from_file(str(Path(__file__).with_name("ui.py")), default_timeout=90).run()
        page.sidebar.text_input[0].input(admin)
        button(page, "Đăng nhập").click().run()
        require(any(t.value == "Quản trị viên" for t in page.sidebar.text), "đăng nhập")

        require(api.get("/validation").status_code == 403, "bảo vệ danh sách xác thực")
        require(get("/validation") == list(source), "kiểm tra thứ tự 20 mã")
        page.main.radio[0].set_value("Đối chiếu C3").run()
        page.main.selectbox[0].set_value(sample_id).run()
        button(page, "Kiểm tra").click().run()
        require(not page.exception and not page.error and len(page.main.text) > 0, "gửi tin")
        mid = page.main.text[0].value
        matching = [m for m in get("/messages") if m["message_id"] == mid]
        require(len(matching) == 1, "đối chiếu mã tin")
        row = matching[0]
        require(row["sample_id"] is None, "tách tập xác thực khỏi danh mục duyệt")
        flags, versions = displayed(page, row, health)
        after = get("/stats")
        delta = {k: after[k] - before[k] for k in COUNTS}
        require(delta == {"total": 1, "spam": int(flags["spam"]),
                          "offensive": int(flags["offensive"]),
                          "both": int(all(flags.values()))}, "đếm một lần")

        page.run()
        require(page.main.text[0].value == mid, "giữ mã tin sau tải lại")
        displayed(page, row, health)
        page.sidebar.radio[0].set_value("Thống kê").run()
        for _ in range(2):
            require([m.value for m in page.metric] == [str(after[k]) for k in COUNTS],
                    "đối chiếu số liệu trên màn hình")
            require(get("/stats") == after, "giữ số liệu sau tải lại")
            page.run()

        page.sidebar.radio[0].set_value("Tra mẫu và đề xuất").run()
        empty = {}
        for task in TASKS:
            page.main.radio[0].set_value(task).run()
            require(page.main.selectbox[0].value == mid and page.main.radio[0].value == task,
                    "chọn đúng tin và tác vụ")
            button(page, "Tra mẫu gần nhất").click().run()
            # Kiểm tra thêm HTTP 200 để loại trường hợp giao diện vừa gặp lỗi mạng.
            response = api.post("/lookup", json={"task": task, "text": text},
                                headers={"X-Admin-Token": admin})
            empty[task] = (response.status_code == 200 and response.json()["match"] is None
                           and any("Không có gợi ý" in t.value for t in page.main.info))
            require(empty[task], "đối chiếu kho trống " + task)
            button(page, "Gửi đề xuất")  # Chỉ kiểm tra nút, không bấm.
            displayed(page, row, health)
        button(page, "Đăng xuất").click().run()
        require("token" not in page.session_state and "last" not in page.session_state,
                "kết thúc phiên")
        require(get("/stats") == after, "giữ nguyên thống kê sau tra cứu")
        require(get("/feedback", reviewer) == feedback, "giữ nguyên phản hồi")
        return {
            "sample_id": sample_id, "message_id": mid, "flags": flags, "versions": versions,
            "mode": "Đối chiếu C3", "validation_not_exportable": True,
            "flags_match_messages": True, "versions_match_messages_and_health": True,
            "stats_delta": delta, "stats_match_ui": True, "rerender_unchanged": True,
            "lookup_empty": empty, "manual_proposal_available": True, "feedback_unchanged": True,
        }
