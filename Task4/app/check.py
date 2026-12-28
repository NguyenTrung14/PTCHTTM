"""Chạy pytest với API Uvicorn thực, cổng tạm và SQLite tạm. Chỉ ghi tên và trạng thái."""
import os
import platform
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from app.uci import archive, describe

CASES = (
    ("no_flags", "Không có cờ", "Hai cờ đều tắt"),
    ("spam_only", "Chỉ cảnh báo tin rác", "Chỉ spam bật"),
    ("offensive_only", "Chỉ cảnh báo xúc phạm", "Chỉ offensive bật"),
    ("both", "Hai cảnh báo", "Cả hai cờ bật"),
    ("empty_text", "Trống và toàn khoảng trắng", "HTTP 422 cho cả hai"),
    ("boundary_500", "Tin thật dài 500 ký tự", "HTTP 200 và đủ năm trường"),
    ("boundary_501", "Tin thật dài 501 ký tự", "HTTP 422"),
    ("missing_models", "UCI dòng 2 và 3, thiếu mô hình", "HTTP 503 cho cả hai, không ghi tin"),
    ("single_correction", "olid-99294 · nhãn nguồn NOT, dự đoán OFF", "Đề xuất sửa một cờ ở trạng thái chờ, giữ cả hai cờ gốc"),
    ("reload", "Gửi một tin có hai cờ rồi đọc lại", "Tổng và từng bộ đếm tăng một lần"),
)
LOOKUP = (
    ("nearest", "Mã do TV1 chọn", "Khớp mã, tác vụ và khoảng cách cosine"),
    ("cross_task", "Mẫu thuộc kho còn lại", "Chỉ trả mã đích đúng tác vụ"),
    ("empty_case", "Cùng truy vấn với kho trống", "Không gợi ý, kho vẫn rỗng"),
)


class Results:
    def __init__(self):
        self.status = {}

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed or report.skipped:
            self.status[report.nodeid] = report.outcome

    def table(self, title, cases):
        states = {node.split("::")[-1]: status for node, status in self.status.items()}
        out = [f"## {title}", "",
               "| Ca | Đầu vào | Mong đợi | Thực tế | Trạng thái | Bằng chứng pytest |",
               "|---|---|---|---|---|---|"]
        for i, (key, case, expected) in enumerate(cases, 1):
            from app import team
            if team.enabled():
                ids = dict(team.CASES, reload=team.CASES["both"], boundary_500="olid-92513")
                if key in ids:
                    case = ids[key] + " · " + case
            name = "test_" + key
            status = states.get(name)
            if status == "passed":
                actual, label = expected, "Đạt"
            elif status == "failed":
                actual, label = "Kiểm tra thất bại", "Lỗi"
            elif status == "skipped":
                actual, label = "[CHỜ KẾT QUẢ]", "Chờ đầu vào"
            else:
                actual, label = "Chưa có lần chạy", "Chưa chạy"
            out.append(f"| {i} | {case} | {expected} | {actual} | {label} | " + chr(96) + name + chr(96) + " |")
        return out + [""]

    def write(self, stamp, result):
        now = stamp.strftime("%d/%m/%Y %H:%M:%S %z")
        folder = Path("evidence")
        folder.mkdir(exist_ok=True)
        report = folder / stamp.strftime("pytest-%Y%m%d-%H%M%S-%f.md")
        counts = {s: list(self.status.values()).count(s) for s in ("passed", "failed", "skipped")}
        out = ["# Kiểm thử TV3 trên máy cục bộ", "",
               f"Lần chạy {now}. Python {platform.python_version()} trên {platform.system()}.",
               "", f"pytest trả mã {int(result)}. Có **{counts['passed']} đạt, {counts['failed']} lỗi, "
               f"{counts['skipped']} bỏ qua**. Mỗi phép kiểm tra dưới đây có một mã pytest.",
               "", "Các con số trên gồm cả kiểm tra kỹ thuật. Chỉ tính nghiệm thu theo hai bảng dưới. "
               "Trạng thái bỏ qua không được cộng vào số đạt. Đối chiếu C5 và ảnh thao tác UI cần bằng chứng riêng.", "",
               "Chạy lại bằng " + chr(96) + "python -m app.check" + chr(96) + " từ thư mục TV3. "
               "Các nguyên nhân bỏ qua xuất hiện trên màn hình pytest với tùy chọn -rs.", ""]
        out += self.table("D4 · 10 ca chức năng", CASES)
        out += self.table("D3 và D4 · 3 ca tra cứu của TV1", LOOKUP)
        out += ["Ca kho trống ở bảng tra cứu chỉ xác nhận phần gợi ý. "
                "Bước chấp nhận hoặc từ chối cần quyết định thật và được kiểm tra riêng ở test_review_replay.",
                "", "## Kết quả từng bài", "", "| Bài kiểm tra | Trạng thái |", "|---|---|"]
        for node, status in self.status.items():
            out.append("| " + chr(96) + node + chr(96) + " | " + status + " |")
        out += ["", "## Môi trường", "",
                ", ".join(f"{n} {version(n)}" for n in ("fastapi", "pydantic", "httpx", "uvicorn",
                "streamlit", "chromadb", "scikit-learn", "joblib", "pytest", "prometheus-client")) + ".",
                "", "API dành cho kiểm tra giao diện chạy trên loopback, với SQLite tạm và không nạp mô hình. "
                "Các bài cần mô hình dùng thư mục tài sản được cấu hình và cơ sở dữ liệu tạm riêng. "
                "Không lưu văn bản tin, khóa truy cập hoặc nội dung phản hồi vào biên bản."]
        with report.open("x", encoding="utf-8") as f:
            f.write("\n".join(out)+"\n")
        print("Biên bản:", report)


def main():
    # Streamlit có thể đổi bộ ghi nhật ký của Uvicorn khi nạp trong cùng tiến trình.
    if sys.argv[1:] == ["--pytest"]:
        import pytest
        start = datetime.now().astimezone()
        run = Results()
        result = pytest.main(["-q", "-rs", "--tb=no", "tests"], plugins=[run])
        run.write(start, result)
        return int(result)

    import uvicorn
    from app.main import create_app
    if archive().is_file():
        describe(archive().read_bytes())
    with tempfile.TemporaryDirectory() as temp, socket.socket() as sock:
        for role in ("ADMIN", "REVIEWER"):
            os.environ[f"TV3_{role}_TOKEN"] = secrets.token_urlsafe(32)
        sock.bind(("127.0.0.1", 0))
        os.environ["TV3_API"] = "http://127.0.0.1:" + str(sock.getsockname()[1])
        app = create_app(Path(temp), Path(temp)/"absent", loader="")
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(400):
                if server.started:
                    break
                if not thread.is_alive():
                    raise SystemExit("Chưa mở được máy chủ kiểm thử.")
                time.sleep(0.05)
            if not server.started:
                raise SystemExit("Hết thời gian khởi động API.")
            sys.stdout.flush()
            return subprocess.call([sys.executable, "-m", "app.check", "--pytest"])
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    raise SystemExit(main())
