"""Nguồn UCI chỉ dùng kiểm tra HTTP. Không tự tải khi khởi động hoặc chạy pytest."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from app.sources import asset_path

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DIGEST = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"


def archive():
    return Path(os.environ.get("TV3_UCI", asset_path() / "uci.zip"))


def rows(raw: bytes):
    with ZipFile(BytesIO(raw)) as z:
        if z.getinfo("SMSSpamCollection").file_size > 2_000_000:
            raise ValueError("Kích thước tệp không khớp.")
        content = z.read("SMSSpamCollection")
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("Nội dung nguồn đã đổi. Cần đối chiếu với TV1 trước khi dùng.")
    for i, line in enumerate(content.decode("utf-8").split("\n"), 1):
        if line:
            label, text = line.rstrip("\r").split("\t", 1)
            yield i, label, text


def describe(raw):
    counts = {500: 0, 501: 0}
    total = 0
    longest = 0
    for i, label, text in rows(raw):
        size = len(text.strip())
        total += 1
        if size in counts:
            counts[size] += 1
        longest = max(longest, size)
    print(f"UCI · {total} dòng · dài nhất {longest} · số tin theo độ dài {counts}")
    print(f"SHA-256 SMSSpamCollection = {DIGEST}")


if __name__ == "__main__":
    path = archive()
    if path.is_file():
        describe(path.read_bytes())
    else:
        if os.getenv("TV1_ROOT") and path.resolve().is_relative_to(Path(os.environ["TV1_ROOT"]).resolve()):
            raise SystemExit("Thiếu ZIP ở Task1. Giữ nguyên Task1 và đặt TV3_UCI vào thư mục của TV3.")
        with urlopen(URL, timeout=40) as response:
            raw = response.read(2_000_000)
        describe(raw)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(raw)
