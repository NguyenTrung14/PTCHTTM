"""Đối chiếu riêng /predict trong cùng đợt D2 bằng bộ đếm Prometheus."""
import math
import time

PROM = "http://127.0.0.1:19090/api/v1/query"
TARGET = 'job="tv3",instance="api:8000"'
UP = "up{" + TARGET + "}"
SELECTOR = ('{__name__=~"tv3_requests_total|tv3_errors_total|tv3_request_seconds_bucket",'
            'route="/predict",' + TARGET + '}')


def query(session, expression, at=None):
    r = session.get(PROM, params={"query": expression, "time": at},
                    timeout=5, allow_redirects=False)
    if r.status_code != 200:
        raise RuntimeError("Lỗi truy vấn Prometheus.")
    reply = r.json()
    if reply.get("status") != "success" or reply["data"]["resultType"] != "vector":
        raise RuntimeError("Kết quả Prometheus không hợp lệ.")
    return reply["data"]["result"]


def one(session, expression, at=None):
    result = query(session, expression, at)
    if len(result) != 1:
        raise RuntimeError("Không tìm được duy nhất một API.")
    return float(result[0]["value"][1])


def snapshot(session):
    # Hai lần cập nhật để loại cả lượt scrape có thể đang diễn ra lúc gọi.
    stamp = one(session, "timestamp(" + UP + ")")
    for _ in range(2):
        until = time.monotonic() + 8
        while time.monotonic() < until:
            time.sleep(.25)
            current = one(session, "timestamp(" + UP + ")")
            if current > stamp and one(session, UP, current) == 1:
                stamp = current
                break
        else:
            raise RuntimeError("Quá hạn chờ Prometheus lấy số liệu.")

    counters = {"requests": {}, "errors": {}, "buckets": {}}
    for sample in query(session, SELECTOR, stamp):
        labels = sample["metric"]
        count = float(sample["value"][1])
        if not count.is_integer() or count < 0:
            raise RuntimeError("Bộ đếm không hợp lệ.")
        if labels["__name__"] == "tv3_request_seconds_bucket":
            group, key = "buckets", labels["le"]
        elif labels["__name__"] == "tv3_errors_total":
            group, key = "errors", labels["status"]
        elif labels["method"] == "POST":
            group, key = "requests", labels["status"]
        else:
            continue
        if key in counters[group]:
            raise RuntimeError("Trùng chuỗi thời gian.")
        counters[group][key] = int(count)
    if not counters["requests"] or "+Inf" not in counters["buckets"]:
        raise RuntimeError("Chưa có đủ bộ đếm /predict.")
    return {"scrape_unix": stamp, **counters}


def percentile_ms(buckets):
    """Ước lượng như histogram cổ điển, nội suy theo ngưỡng giây."""
    target = buckets["+Inf"] * .95
    if not target:
        return None
    lower, seen = 0, 0
    for upper, count in sorted((float(k), n) for k, n in buckets.items()):
        if count >= target:
            if math.isinf(upper):
                return None  # Không suy đoán độ trễ ngoài ngưỡng hữu hạn cuối.
            return 1000 * (lower + (upper - lower) * (target - seen) / (count - seen))
        lower, seen = upper, count
    return None


def reconcile(session, before, after, client):
    end = after["scrape_unix"]
    elapsed = round((end - before["scrape_unix"]) * 1000)
    if elapsed <= 0:
        raise RuntimeError("Cửa sổ Prometheus không hợp lệ.")
    interval = f"[{elapsed + 1}ms]"
    healthy = one(session, "min_over_time(" + UP + interval + ")", end) == 1
    resets = one(session, "sum(resets(" + SELECTOR + interval + "))", end)
    diff = {}
    for key in ("requests", "errors", "buckets"):
        a, b = before[key], after[key]
        if not a.keys() <= b.keys() or any(b[k] < a[k] for k in a):
            raise RuntimeError("Mất hoặc đặt lại bộ đếm.")
        diff[key] = {k: value - a.get(k, 0) for k, value in b.items()}
    n = sum(diff["requests"].values())
    errors = sum(diff["errors"].values())
    by_status = sum(num for code, num in diff["requests"].items() if int(code) >= 400)
    bins = [diff["buckets"][k] for k in sorted(diff["buckets"], key=float)]
    match = (healthy and resets == 0 and bins == sorted(bins)
             and n == bins[-1] == client["requests"] and errors == by_status == client["errors"])
    return {"requests": n, "errors": errors, "error_rate": errors/n if n else None,
            "p95_ms_estimate": percentile_ms(diff["buckets"]), "matches_counts": match,
            "up_throughout": healthy, "counter_resets": resets, "delta": diff}
