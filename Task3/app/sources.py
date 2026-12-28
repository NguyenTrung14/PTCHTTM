"""Đọc tệp do nhóm bàn giao. Không tự thêm hoặc suy ra nhãn."""
import json
import os
import re
from pathlib import Path

TASKS = ("spam", "offensive")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")


def asset_path() -> Path:
    return Path(os.environ.get("TV3_ASSETS", "assets")).resolve()


def data_path() -> Path:
    return Path(os.environ.get("TV3_DATA", "data")).resolve()


def valid_length(size: int) -> bool:
    return 1 <= size <= 500


def clean(text: str) -> str:
    text = text.strip()
    if not valid_length(len(text)):
        raise ValueError("Độ dài không hợp lệ.")
    text.encode("utf-8")
    return text


def read_approved(assets_dir: Path) -> dict[str, dict]:
    """Danh sách đóng. Chỉ một dòng không hợp lệ cũng ngừng nhận cả lô."""
    records = {}
    seen = set()
    with (assets_dir / "approved.jsonl").open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (not isinstance(row, dict)
                    or row.get("approved") is not True or row.get("anonymized") is not True
                    or row.get("task") not in TASKS or not isinstance(row.get("text"), str)
                    or not all(isinstance(row.get(k), str) and IDENTIFIER.fullmatch(row[k])
                               for k in ("sample_id", "source_ref"))):
                raise ValueError(f"Dòng {line_no} thiếu điều kiện duyệt.")
            key = row["sample_id"]
            source = (row["task"], row["source_ref"])
            if key in records or source in seen:
                raise ValueError(f"Trùng mã ở dòng {line_no}.")
            row["text"] = clean(row["text"])
            records[key] = row
            seen.add(source)
    return records
