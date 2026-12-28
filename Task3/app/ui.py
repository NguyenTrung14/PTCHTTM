"""Giao diện cục bộ. Chỉ FastAPI được đọc mô hình và cơ sở dữ liệu."""

import os
from urllib.parse import quote, urlsplit

import httpx
import streamlit as st


st.set_page_config(page_title="Lọc tin nhắn · Nhóm 8", layout="centered")
state = st.session_state
TASKS = {"spam": "Tin rác", "offensive": "Xúc phạm"}
PAGES = ["Kiểm tra tin", "Thống kê", "Tra mẫu và đề xuất", "Duyệt phản hồi"]
STATUS = {"pending": "Chờ duyệt", "approved": "Đã chấp nhận", "rejected": "Đã từ chối"}
API = os.getenv("TV3_API", "http://127.0.0.1:8000").rstrip("/")


def local_address():
    # Chỉ chấp nhận loopback hoặc đúng tên dịch vụ nội bộ của Docker Compose.
    try:
        parsed = urlsplit(API)
        return (
            parsed.scheme == "http"
            and not (parsed.path or parsed.query or parsed.fragment)
            and parsed.username is None
            and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            and parsed.port != 0
        ) or API == "http://api:8000"
    except ValueError:
        return False


def request(path, *, post=False, body=None, token=None, quiet=False):
    """Không tự thử lại thao tác ghi. Không in lỗi thô, nội dung hay khóa."""
    private = path not in {"/health", "/predict"}
    headers = {"X-Admin-Token": token or state.get("token", "")} if private else {}
    try:
        response = httpx.request(
            "POST" if post else "GET", API + path, headers=headers, json=body,
            trust_env=False, timeout=45 if post else 5, follow_redirects=False,
        )
        if response.is_success:
            return response.json()
        errors = {
            401: "Khóa truy cập không hợp lệ.",
            403: "Khóa không hợp lệ hoặc thiếu quyền thực hiện thao tác này.",
            404: "Không tìm thấy bản ghi. Hãy làm mới danh sách.",
            409: "Bản ghi đã thay đổi hoặc đề xuất đã tồn tại. Hãy làm mới danh sách.",
            422: "Yêu cầu không hợp lệ. Hãy kiểm tra lại các trường.",
            503: "Dịch vụ chưa sẵn sàng. Hãy kiểm tra cấu hình API và các tệp đầu vào.",
        }
        error = errors.get(response.status_code, "API không xử lý được yêu cầu.")
        if response.status_code == 503 and path.endswith("/predict"):
            error = "Chưa thể dự đoán. Kiểm tra lại cả hai bộ lọc trên máy chạy API."
        if response.status_code == 503 and path == "/samples":
            error = "Chưa đọc được danh sách mẫu. Hãy kiểm tra tệp approved.jsonl của TV1."
    except httpx.TimeoutException:
        error = "API phản hồi chậm. Hãy kiểm tra trạng thái trước khi gửi lại."
    except (httpx.HTTPError, ValueError):
        error = "Không đọc được phản hồi từ API cục bộ."
    if not quiet:
        st.error(error)
    return None


def clear_result():
    for key in ("last", "draft", "selected_message"):
        state.pop(key, None)


def logout():
    clear_result()
    for key in ("token", "page", "sample", "pending"):
        state.pop(key, None)


def sidebar(health):
    st.subheader("Lọc tin nhắn")
    st.caption("Nhóm 8  ·  INT14151  ·  RA24")
    page = st.radio("Chức năng", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.markdown("**Trạng thái bộ lọc**")
    if not health:
        st.warning("Mất kết nối API")
    else:
        for task, title in TASKS.items():
            model = health[task]
            if model["ready"]:
                st.success(f"{title} · Sẵn sàng")
                st.text(model["version"])
            else:
                st.warning(f"{title} · Chưa sẵn sàng")
    st.button("Làm mới", help="Cập nhật trạng thái và danh sách, không gửi lại tin.")
    st.divider()
    st.markdown("**Quản trị**")
    stats = None
    if not state.get("token"):
        with st.form("login", clear_on_submit=True):
            key = st.text_input("Khóa truy cập", type="password")
            if st.form_submit_button("Đăng nhập"):
                if key and key.isascii() and key.isprintable() and key == key.strip():
                    stats = request("/stats", token=key)
                    if stats is not None:
                        state.token = key
                        st.rerun()
                else:
                    st.warning("Kiểm tra khóa truy cập.")
    else:
        stats = request("/stats")
        if stats is not None:
            st.text("Người duyệt" if stats["role"] == "reviewer" else "Quản trị viên")
        st.button("Đăng xuất", on_click=logout)
    return page, stats


def flag(value):
    return "Có" if value else "Không"


def show_result(row):
    st.caption("Mã tin")
    st.text(row["message_id"])
    for column, (task, title) in zip(st.columns(2), TASKS.items()):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            if row[task]:
                st.warning("Có cảnh báo")
            else:
                st.success("Không cảnh báo")
            st.caption("Phiên bản bộ lọc")
            st.text(row[task + "_version"])


def inspect_message(ready, authenticated):
    st.write("Kiểm tra hai dấu hiệu độc lập trong một tin nhắn tiếng Anh.")
    if not ready:
        st.info("Cần kết nối API và nạp đủ hai mô hình để kiểm tra tin.")
    mode = st.radio("Nguồn tin", ["Nhập tin", "Đối chiếu C3", "Mẫu đã duyệt"],
                    horizontal=True) if authenticated else "Nhập tin"
    use_sample = mode == "Mẫu đã duyệt"
    source_id = None
    sample_id, text, submitted = None, None, False
    if mode == "Đối chiếu C3":
        source_ids = request("/validation")
        if source_ids:
            source_id = st.selectbox("Mã xác thực", source_ids)
            st.caption("20 tin thật do TV2 chọn từ UCI và OLID. Mỗi lần kiểm tra tính một lượt. "
                       "Tin xác thực không được xuất để huấn luyện.")
            submitted = st.button("Kiểm tra", type="primary", disabled=not ready,
                                  key=f"validation:{source_id}")
        elif source_ids is not None:
            st.info("Chưa kết nối với PTCHTTM.")
    elif use_sample:
        samples = request("/samples")
        if samples:
            tasks = {s["sample_id"]: s["task"] for s in samples}
            sample_id = st.selectbox("Mã mẫu", list(tasks), key="sample")
            if sample_id not in tasks:
                st.warning("Danh sách mẫu đã đổi. Hãy chọn lại mã mẫu.")
                return
            st.caption("Tác vụ nguồn · " + TASKS[tasks[sample_id]])
            submitted = st.button("Kiểm tra", type="primary", disabled=not ready,
                                  key=f"predict:{sample_id}:{tasks[sample_id]}")
        elif samples is not None:
            st.info("Chưa có mẫu đã duyệt. Hãy kiểm tra tệp nguồn của TV1.")
    else:
        with st.form("check", clear_on_submit=True):
            text = st.text_area("Tin nhắn tiếng Anh", height=140, key="draft").strip()
            st.caption("1–500 ký tự sau khi bỏ khoảng trắng hai đầu. Chỉ dùng tin được phép sử dụng.")
            submitted = st.form_submit_button("Kiểm tra", type="primary", disabled=not ready)
    if submitted:
        state.pop("last", None)
        state.pop("selected_message", None)
        if source_id:
            row = request(f"/validation/{quote(source_id, safe='')}/predict", post=True)
        elif use_sample:
            row = request(f"/samples/{quote(sample_id, safe='')}/predict", post=True)
        elif not 1 <= len(text) <= 500:
            st.error("Tin phải có từ 1 đến 500 ký tự sau khi bỏ khoảng trắng hai đầu.")
            return
        else:
            row = request("/predict", post=True, body={"text": text})
        if row:
            state.last = {"row": row, "text": text, "sample_id": sample_id, "source_id": source_id}
    if "last" in state:
        st.subheader("Kết quả gần nhất")
        if state.last["sample_id"]:
            st.text("Mã mẫu nguồn · " + state.last["sample_id"])
        if state.last.get("source_id"):
            st.caption("Mã xác thực C3 · " + state.last["source_id"])
        show_result(state.last["row"])
        st.caption("Hệ thống chỉ cảnh báo. Tin nhập tay được giữ tạm trong phiên để tra mẫu.")
        st.button("Xóa kết quả khỏi phiên", on_click=clear_result)


def statistics(stats):
    labels = {"total": "Tổng số tin", "spam": "Tin rác", "offensive": "Xúc phạm", "both": "Cả hai cờ"}
    for column, (field, label) in zip(st.columns(4), labels.items()):
        column.metric(label, stats[field])
    st.caption("Mỗi mã tin được tính một lần trong tổng số, kể cả khi cả hai cờ cùng bật.")
    st.subheader("Tin gần đây")
    rows = request("/messages")
    if rows is None:
        return
    choice = st.selectbox("Lọc theo cảnh báo", ["Tất cả", "Tin rác", "Xúc phạm", "Cả hai cờ", "Không có cờ"])
    table = []
    for row in rows:
        spam, offensive = row["spam"], row["offensive"]
        if {"Tất cả": True, "Tin rác": spam, "Xúc phạm": offensive,
            "Cả hai cờ": spam and offensive, "Không có cờ": not (spam or offensive)}[choice]:
            table.append({
                "Thời điểm": row["created_at"], "Tin rác": flag(spam), "Xúc phạm": flag(offensive),
                "Mã tin": row["message_id"], "Mã mẫu": row.get("sample_id"),
            })
    if table:
        st.dataframe(table, hide_index=True)
    else:
        st.info("Chưa có tin phù hợp với bộ lọc.")


def lookup(row, task):
    """Tra bằng nguồn đã duyệt hoặc đúng nội dung gắn với mã tin gần nhất."""
    last = state.get("last")
    if row.get("sample_id"):
        path = f"/samples/{quote(row['sample_id'], safe='')}/lookup"
        body = {"task": task, "message_id": row["message_id"]}
    elif last and last["row"]["message_id"] == row["message_id"] and last.get("source_id"):
        path = f"/validation/{quote(last['source_id'], safe='')}/lookup"
        body = {"task": task}
    elif last and last["row"]["message_id"] == row["message_id"] and last["text"]:
        path = "/lookup"
        body = {"task": task, "text": last["text"]}
    else:
        st.info("Phiên này không có nội dung để tra mẫu. Có thể đối chiếu thủ công theo mã tin.")
        return
    lookup_key = f"lookup:{row['message_id']}:{row.get('feedback_id', '')}:{task}"
    if st.button("Tra mẫu gần nhất", key=lookup_key):
        result = request(path, post=True, body=body, quiet=True)
        match = result and result["match"]
        if not match or match["task"] != task:
            st.info("Không có gợi ý khả dụng. Bạn có thể tiếp tục đối chiếu thủ công.")
        else:
            with st.container(border=True):
                st.caption("Mã mẫu tham khảo cùng tác vụ")
                st.text(match["sample_id"])
                if match["sample_id"] == row.get("sample_id"):
                    st.warning("Kết quả trùng chính mẫu đang xét. Hãy kiểm tra nhãn bằng nguồn độc lập.")
                st.text(f"Khoảng cách cosine · {match['distance']:.5f}")
                st.text("Phiên bản TF-IDF · " + match["version"])
                st.caption("Khoảng cách nhỏ hơn cho biết mẫu gần hơn. Gợi ý không tự đổi nhãn.")


def propose():
    rows = request("/messages")
    if not rows:
        if rows is not None:
            st.info("Chưa có tin để đối chiếu.")
        return
    messages = {r["message_id"]: r for r in rows}
    ids = list(messages)
    if "last" in state:
        latest = state.last["row"]["message_id"]
        if latest in ids:
            ids.remove(latest)
            ids.insert(0, latest)
    selected = st.selectbox("Mã tin", ids, key="selected_message")
    if selected not in messages:
        st.warning("Danh sách tin đã đổi. Hãy chọn lại mã tin.")
        return
    row = messages[selected]
    if row.get("sample_id"):
        st.text("Mã mẫu nguồn · " + row["sample_id"])
    show_result(row)
    task = st.radio("Tác vụ", list(TASKS), format_func=TASKS.get, horizontal=True)
    lookup(row, task)
    st.divider()
    st.caption("Chỉ đề xuất thay đổi một cờ. Dự đoán gốc vẫn được giữ nguyên.")
    proposed = not row[task]
    st.markdown(f"**{TASKS[task]}** · {flag(row[task])} → {flag(proposed)}")
    if st.button("Gửi đề xuất", type="primary", key=f"propose:{selected}:{task}:{proposed}"):
        saved = request("/feedback", post=True, body={
            "message_id": selected, "task": task, "proposed": proposed,
        })
        if saved:
            st.success("Đã gửi đề xuất. Phản hồi đang chờ duyệt.")
            st.text(saved["feedback_id"])


def review(reviewer):
    if "notice" in state:
        st.success(state.pop("notice"))
    rows = request("/feedback")
    if rows is None:
        return
    pending = {r["feedback_id"]: r for r in rows if r["status"] == "pending"}
    if not pending:
        st.info("Không có phản hồi chờ duyệt trong danh sách.")
    else:
        selected = st.selectbox("Mã phản hồi", list(pending), key="pending")
        if selected not in pending:
            st.warning("Danh sách chờ duyệt đã đổi. Hãy chọn lại mã phản hồi.")
            return
        row = pending[selected]
        st.text("Mã tin · " + row["message_id"])
        if row.get("sample_id"):
            st.text("Mã mẫu nguồn · " + row["sample_id"])
        st.text("Phiên bản bộ lọc · " + row["version"])
        st.markdown(f"**{TASKS[row['task']]}** · {flag(row['original'])} → {flag(row['proposed'])}")
        lookup(row, row["task"])
        if reviewer:
            st.caption("Hãy kiểm tra nguồn trước khi quyết định. Mỗi đề xuất chỉ được xử lý một lần.")
            yes, no = st.columns(2)
            accept = yes.button("Chấp nhận", type="primary", key=f"approve:{selected}")
            reject = no.button("Từ chối", key=f"reject:{selected}")
            if accept or reject:
                decision = "approved" if accept else "rejected"
                saved = request(f"/feedback/{quote(selected, safe='')}/review", post=True,
                                body={"decision": decision})
                if saved:
                    state.notice = STATUS[saved["status"]] + " phản hồi."
                    st.rerun()
        else:
            st.info("Chỉ người duyệt có quyền chấp nhận hoặc từ chối.")
    if rows:
        st.subheader("Lịch sử phản hồi")
        st.dataframe([{
            "Trạng thái": STATUS[r["status"]], "Tác vụ": TASKS[r["task"]],
            "Nhãn gốc": flag(r["original"]), "Đề xuất": flag(r["proposed"]),
            "Mã tin": r["message_id"], "Mã phản hồi": r["feedback_id"],
            "Thời điểm": r["created_at"],
        } for r in rows], hide_index=True)


if not local_address():
    st.error("TV3_API phải trỏ đến API cục bộ hoặc dịch vụ api của Docker Compose.")
    st.stop()

health = request("/health", quiet=True)
with st.sidebar:
    page, stats = sidebar(health)
st.title(page)
if page == PAGES[0]:
    inspect_message(bool(health and health["ready"]), stats is not None)
elif stats is None:
    st.info("Đăng nhập bằng khóa quản trị hoặc khóa người duyệt ở thanh bên.")
elif page == PAGES[1]:
    statistics(stats)
elif page == PAGES[2]:
    propose()
else:
    review(stats["role"] == "reviewer")
