"""Xuất cục bộ để TV1 kiểm tra D3. Không truyền qua mạng."""
import argparse
import json
from pathlib import Path

from app.sources import asset_path, data_path, read_approved
from app.storage import Store


def export(output: Path):
    folder = data_path()
    if not (folder / "tv3.sqlite3").is_file():
        raise SystemExit("Chưa có SQLite của ứng dụng.")
    try:
        approved = read_approved(asset_path())
    except (OSError, ValueError):
        raise SystemExit("Thiếu danh sách đã duyệt hợp lệ của TV1.") from None
    rows = list(Store(folder).exportable(approved))
    if not rows:
        raise SystemExit("Chưa có phản hồi đủ điều kiện. Không tạo tệp trống.")
    with output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Đã xuất {len(rows)} phản hồi. TV1 cần kiểm tra trùng lặp, nguồn và tập chia.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
