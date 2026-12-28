"""Khởi động API và trang quản trị cục bộ từ thư mục TV3."""
import argparse
from getpass import getpass
import os
import subprocess
import sys
import threading
import time

import httpx
import uvicorn

from app.main import app


def read_key(prompt):
    """Trên Windows, hiện một dấu * cho mỗi ký tự mà không in khóa."""
    if os.name != "nt":
        return getpass(prompt)

    import msvcrt

    if not sys.stdin or not sys.stdin.isatty():
        raise SystemExit("Hãy mở PTCHTTM.cmd trong cửa sổ dòng lệnh để nhập khóa.")

    for char in prompt:
        msvcrt.putwch(char)
    chars = []
    try:
        while True:
            char = msvcrt.getwch()
            if char in ("\r", "\n"):
                return "".join(chars)
            if char == "\x03":
                raise KeyboardInterrupt
            if char in ("\x00", "\xe0"):
                msvcrt.getwch()  # Bỏ mã thứ hai của phím mũi tên hoặc phím chức năng.
            elif char == "\b":
                if chars:
                    chars.pop()
                    for back in "\b \b":
                        msvcrt.putwch(back)
            elif char.isprintable():
                chars.append(char)
                msvcrt.putwch("*")
    finally:
        msvcrt.putwch("\r")
        msvcrt.putwch("\n")


def keys():
    for role, title in (("ADMIN", "quản trị"), ("REVIEWER", "duyệt")):
        name = f"TV3_{role}_TOKEN"
        if name not in os.environ:
            os.environ[name] = read_key(f"Khóa {title} của phiên này (Enter để tắt quyền): ")
        value = os.environ[name]
        if value and not (value.isascii() and value.isprintable() and value.strip() == value):
            raise SystemExit("Dùng khóa ASCII, không có khoảng trắng ở đầu hay cuối.")
    if os.environ["TV3_ADMIN_TOKEN"] and os.environ["TV3_ADMIN_TOKEN"] == os.environ["TV3_REVIEWER_TOKEN"]:
        raise SystemExit("Hai khóa phải khác nhau.")


def launch(check=False):
    if not check:
        keys()
    api = "http://127.0.0.1:8000"
    ui = "http://127.0.0.1:8501"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000, access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    process = None
    try:
        while not server.started:
            if not thread.is_alive():
                raise SystemExit("Không mở được API. Kiểm tra cổng 8000 và quyền ghi SQLite.")
            time.sleep(0.1)
        env = {k: v for k, v in os.environ.items() if k not in ("TV3_ADMIN_TOKEN", "TV3_REVIEWER_TOKEN")}
        env["TV3_API"] = api
        process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/ui.py",
                                    "--server.address=127.0.0.1", "--server.port=8501",
                                    "--server.headless=true", "--browser.gatherUsageStats=false"], env=env)
        with httpx.Client(trust_env=False, timeout=3) as client:
            print("GET /health", client.get(api + "/health").raise_for_status().json())
            if app.state.filters.errors:
                print("Bộ lọc chưa nạp được", app.state.filters.errors)
            for _ in range(100):
                if process.poll() is not None:
                    raise SystemExit("Không mở được Streamlit. Kiểm tra cổng 8501.")
                try:
                    if client.get(ui + "/_stcore/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            else:
                raise SystemExit("Không kết nối được giao diện.")
            page = client.get(ui)
            page.raise_for_status()
            print(f"Giao diện {ui} · HTTP {page.status_code}. Dừng bằng Ctrl+C.", flush=True)
        if not check:
            while thread.is_alive() and process.poll() is None:
                time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        server.should_exit = True
        thread.join(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Kiểm tra khởi động, không gửi tin rồi dừng.")
    launch(parser.parse_args().check)
