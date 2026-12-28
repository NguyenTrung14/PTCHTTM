"""D2. Chỉ đo bản thử trên máy nhóm. Chạy từ thư mục TV4."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sys

BASE = Path(__file__).resolve().parents[1]
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")


def approved_texts(path):
    """Đọc một lần, kiểm tra toàn bộ trước khi gửi. Không in dòng lỗi."""
    if path.suffix.lower() != ".jsonl" or not path.is_file():
        raise ValueError("Cần tệp JSONL thật đã duyệt riêng cho D2.")
    raw = path.read_bytes()
    texts, refs = [], set()
    try:
        for line in raw.decode("utf-8-sig").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            if (not isinstance(row, dict) or row.get("approved") is not True
                    or row.get("anonymized") is not True
                    or not isinstance(row.get("source_ref"), str)
                    or not IDENTIFIER.fullmatch(row["source_ref"])
                    or row["source_ref"] in refs or not isinstance(row.get("text"), str)
                    or not 1 <= len(row["text"].strip()) <= 500):
                raise ValueError
            row["text"].encode("utf-8")
            refs.add(row["source_ref"])
            texts.append(row["text"].strip())
    except (ValueError, TypeError):
        raise ValueError("Tệp sai định dạng, thiếu phê duyệt hoặc trùng mã nguồn.") from None
    if not texts:
        raise ValueError("Không có tin hợp lệ để đo.")
    return texts, hashlib.sha256(raw).hexdigest()


def models(session, api):
    res = session.get(api + "/health", timeout=10, allow_redirects=False)
    if res.status_code != 200:
        raise RuntimeError("Lỗi HTTP khi đọc /health.")
    body = res.json()
    result = {}
    for name in ("spam", "offensive"):
        code = body[name]["version"]
        if (body["ready"] is not True or body[name]["ready"] is not True
                or not isinstance(code, str) or not code.strip()):
            raise RuntimeError("Mô hình chưa sẵn sàng.")
        result[name + "_version"] = code
    return result


def measure(args, texts, digest):
    # Locust khởi tạo gevent trước khi nạp requests. Không mở trình duyệt.
    if __package__:
        from .locustfile import API, run_window
        from . import load_prom as prom
    else:
        from locustfile import API, run_window
        import load_prom as prom
    import psutil
    import requests

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = BASE / "evidence" / "D2" / (args.phase + "-" + stamp)
    out.mkdir(parents=True)
    report = {
        "phase": args.phase, "passed": False, "input_sha256": digest, "input_count": len(texts),
        "api": API, "python": platform.python_version(), "locust": version("locust"),
        "machine": {"os": platform.platform(), "cpu": platform.processor(),
                    "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total},
    }
    with requests.Session() as session:
        session.trust_env = False
        try:
            report["stage"] = "health"
            versions = models(session, API)
            report.update(versions)
            report["stage"] = "prometheus"
            if prom.one(session, prom.UP) != 1:
                raise RuntimeError("Prometheus không thấy API.")
            report["stage"] = "warmup"
            report["warmup"] = run_window(texts, versions, warmup=True)
            if report["warmup"]["errors"]:
                raise RuntimeError("Lỗi trong lúc làm nóng.")
            report["stage"] = "baseline"
            report["baseline"] = prom.snapshot(session)
            report["stage"] = "locust"
            client = run_window(texts, versions, warmup=False)
            report.update(client)
            report["stage"] = "compare"
            report["final"] = prom.snapshot(session)
            metrics = prom.reconcile(session, report["baseline"], report["final"], client)
            report["prometheus"] = metrics
            report["models_unchanged"] = models(session, API) == versions
            report["latency_and_errors_ok"] = client["p95_ms"] <= 1000 and client["error_rate"] < .01
            report["passed"] = (report["latency_and_errors_ok"] and report["models_unchanged"]
                                and metrics["matches_counts"])
            report["stage"] = "complete"
        except Exception as exc:
            report["error_type"] = type(exc).__name__
        finally:
            dest = out / "result.json"
            dest.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
            print(dest.relative_to(BASE))
    if report["stage"] != "complete":
        print("Dừng tại bước", report["stage"])
        return 2
    print("Đợt đo đạt ngưỡng." if report["passed"] else "Chưa đạt hoặc chưa đối chiếu được.")
    return 0 if report["passed"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="JSONL thật, đã ẩn danh và được phép thử tải.")
    p.add_argument("--phase", choices=["before", "after"], required=True)
    p.add_argument("--isolated", action="store_true", required=True,
                   help="Xác nhận máy thử, kho riêng, mô hình thật và quyền dùng bộ tin cho D2.")
    args = p.parse_args()
    try:
        texts, digest = approved_texts(args.input)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    except OSError:
        print("Không mở được tệp đầu vào.", file=sys.stderr)
        return 2
    try:
        return measure(args, texts, digest)
    except ImportError:
        print("Kiểm tra môi trường riêng với ops/requirements-load.txt.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
