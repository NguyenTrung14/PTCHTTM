"""C5. So hai bộ lọc gọi trực tiếp với API thật, chỉ trên 20 tin đã duyệt."""
import argparse
from datetime import datetime
import html
import json
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from app.models import load_filter
from app import team
from app.sources import TASKS, IDENTIFIER, asset_path, clean


def inputs(path):
    data = {}
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["sample_id"]
        text = clean(row["text"])
        if (not IDENTIFIER.fullmatch(key) or key in data or text in seen
                or row["approved"] is not True or row["anonymized"] is not True):
            raise ValueError("Bộ đối chiếu cần mã và nội dung riêng, đã duyệt.")
        data[key] = text
        seen.add(text)
    if len(data) != 20:
        raise ValueError("Cần đúng 20 tin khác nhau.")
    return data


def compare(url):
    parsed = urlsplit(url)
    if not (parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "::1", "localhost"}
            and parsed.username is None and not (parsed.path or parsed.query or parsed.fragment)):
        raise ValueError("Chỉ gọi API cục bộ.")
    assets = asset_path()
    data = team.samples() if team.enabled() else inputs(assets / "comparison.jsonl")
    direct = {t: team.TV2Filter(t, direct=True) if team.enabled() else load_filter(t, assets) for t in TASKS}
    versions = {t: direct[t].version for t in TASKS}
    results = []
    with httpx.Client(base_url=url, timeout=90, trust_env=False, follow_redirects=False) as api:
        state = api.get("/health").raise_for_status().json()
        if not state["ready"] or any(state[t]["version"] != versions[t] for t in TASKS):
            raise ValueError("Kiểm tra trạng thái và phiên bản.")
        seen = set()
        for key, text in data.items():
            flags = [direct[t].predict(text) for t in TASKS]
            if not all(type(f) is bool for f in flags):
                raise ValueError("Sai kiểu nhãn trực tiếp.")
            answer = api.post("/predict", json={"text": text}).raise_for_status().json()
            mid = str(UUID(answer["message_id"]))
            if mid in seen:
                raise ValueError("Trùng mã tin.")
            seen.add(mid)
            observed = [answer[t] for t in TASKS]
            if not all(type(f) is bool for f in observed):
                raise ValueError("Sai kiểu nhãn API.")
            if any(answer[t + "_version"] != versions[t] for t in TASKS):
                raise ValueError("Phiên bản đổi giữa lần đối chiếu.")
            results.append((key, mid, *flags, *observed, flags == observed))
    passed = sum(row[-1] for row in results)
    when = datetime.now().astimezone()
    folder = Path("evidence")
    folder.mkdir(exist_ok=True)
    path = folder / when.strftime("C5-%Y%m%d-%H%M%S-%f.md")
    with path.open("x", encoding="utf-8") as report:
        print("# C5 · Đối chiếu tích hợp\n", file=report)
        print(when.isoformat(), f"· Khớp cả hai cờ trên {passed}/20 tin. Đây là kiểm tra tích hợp.\n", file=report)
        if team.enabled():
            print("Dùng đúng 10 SMS và 10 OLID của C3 trên tập validation. So trọng số gốc với API MLflow cục bộ. Chưa xác nhận C4.\n", file=report)
            print("SHA-256 của reload_validation.csv", team.sha(team.tv2()/"evidence/reload_validation.csv"),"\n",file=report)
        for t, v in versions.items():
            print("-", t, html.escape(v).replace("|", "&#124;"), file=report)
        print("\n| Mẫu | Mã tin | Spam trực tiếp | Xúc phạm trực tiếp | Spam API | Xúc phạm API | Khớp |", file=report)
        print("|---|---|---|---|---|---|---|", file=report)
        for row in results:
            print("| " + " | ".join(str(x) for x in row) + " |", file=report)
    print(f"Khớp {passed}/20. Biên bản {path}")
    return int(passed != 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="C5 ghi tối đa 20 lượt vào SQLite của API kiểm thử.")
    parser.add_argument("--api", required=True, help="Địa chỉ API loopback riêng cho C5")
    args = parser.parse_args()
    try:
        raise SystemExit(compare(args.api.rstrip("/")))
    except Exception as exc:
        raise SystemExit(f"Dừng đối chiếu ({type(exc).__name__}). Kiểm tra bộ 20 tin, hai phiên bản và API. "
                         "Có thể đã ghi một phần vào SQLite thử nghiệm. Chưa có kết luận C5.") from None
