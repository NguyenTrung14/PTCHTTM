"""Đối chiếu cục bộ C3 trên 20 tin xác thực, rồi kiểm tra UI. Không ghi vào dữ liệu demo."""
import json
import os
from datetime import datetime
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time

from app import team


def screen():
    from app.ui_check import run
    proof = run(team.CASES["both"])
    now = datetime.now().astimezone()
    proof["checked_at"] = now.isoformat()
    out = Path("evidence") / now.strftime("UI-%Y%m%d-%H%M%S-%f.json")
    with out.open("x", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print("Biên bản Streamlit AppTest", out)


def main():
    import uvicorn
    from app.main import create_app
    if not team.enabled():
        raise SystemExit("Đặt TV3_GROUP trỏ đến PTCHTTM trước khi thử.")
    if len(team.samples()) != 20:
        raise SystemExit("Sai danh sách C3.")
    with TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        os.environ["TV3_API"] = url
        for name in ("TV3_ADMIN_TOKEN", "TV3_REVIEWER_TOKEN"):
            os.environ[name] = secrets.token_urlsafe(32)
        api = create_app(data=Path(tmp), assets=Path(tmp)/"no-catalog")
        server = uvicorn.Server(uvicorn.Config(api, log_level="error", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            limit = time.monotonic() + 180
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= limit:
                    raise SystemExit("Không khởi động được API thử.")
                time.sleep(0.1)
            print("Trạng thái C3", api.state.filters.health(), flush=True)
            if not api.state.filters.health()["ready"]:
                raise SystemExit(f"Kiểm tra phiên bản và thư viện {api.state.filters.errors}")
            for args in (["app.compare", "--api", url], ["app.integration", "--screen"]):
                code = subprocess.call([sys.executable, "-B", "-m", *args])
                if code:
                    raise SystemExit(code)
            print("Đã kiểm tra bằng SQLite tạm. Không lưu nội dung hay tạo phản hồi.")
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    if sys.argv[1:] == ["--screen"]:
        screen()
    else:
        main()
