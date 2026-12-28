"""D2. Chỉ gọi từ load_test.py sau khi kiểm tra đầu vào và máy thử."""
from itertools import cycle
from math import ceil
from time import perf_counter, time
from uuid import UUID

from locust import HttpUser, constant, task
from locust.env import Environment
from gevent.event import Event

API = "http://127.0.0.1:18000"
USERS = 5
SECONDS = 60


def valid_prediction(response, versions):
    if response.status_code != 200:
        return False
    try:
        body = response.json()
        UUID(body["message_id"])
        return (all(type(body[k]) is bool for k in ("spam", "offensive"))
                and all(body[k] == value for k, value in versions.items()))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def run_window(texts, versions, *, warmup, check_only=False):
    """Làm nóng đúng một lượt/người, hoặc phát yêu cầu trong 60 giây."""
    if not check_only and (not texts or not versions):
        raise ValueError("Thiếu bộ tin hoặc mã mô hình.")
    pending = cycle(texts)
    ready, start, drained = Event(), Event(), Event()
    parked = Event()
    participants, finished, durations = [], [], []
    errors = []

    class LocalUser(HttpUser):
        host = API
        wait_time = constant(0)

        def on_start(self):
            self.client.trust_env = False
            self.calls = 0
            participants.append(self)
            if len(participants) == USERS:
                ready.set()
            start.wait()

        @task
        def predict(self):
            if (warmup and self.calls) or perf_counter() >= deadline:
                finished.append(self.calls)
                if len(finished) == USERS:
                    drained.set()
                parked.wait()
                return
            with self.client.post("/predict", name="/predict", json={"text": next(pending)},
                                  allow_redirects=False, timeout=(3, 15),
                                  catch_response=True) as res:
                if valid_prediction(res, versions):
                    res.success()
                else:
                    res.failure("HTTP, cấu trúc hoặc phiên bản không khớp")
            self.calls += 1

    env = Environment(user_classes=[LocalUser], catch_exceptions=False)

    @env.events.request.add_listener
    def observe(response_time, **kwargs):
        durations.append(response_time)

    @env.events.user_error.add_listener
    def failed(**kwargs):
        errors.append(True)
        drained.set()

    runner = env.create_local_runner()
    try:
        runner.start(USERS, spawn_rate=USERS)
        if not ready.wait(timeout=15) or runner.user_count != USERS:
            raise RuntimeError("Chưa đủ năm người dùng.")
        if check_only:
            if env.stats.total.num_requests:
                raise RuntimeError("Đã phát sinh yêu cầu khi kiểm tra bộ chạy.")
            return {"ready_users": runner.user_count, "requests": env.stats.total.num_requests}
        started = time()
        deadline = perf_counter() + SECONDS
        start.set()
        if not drained.wait(timeout=SECONDS + 30) or errors:
            raise RuntimeError("Không thu đủ kết quả Locust.")
        ended = time()
        stats = env.stats.get("/predict", "POST")
        n = stats.num_requests
        if (len(finished) != USERS or min(finished) < 1 or runner.user_count != USERS
                or n != sum(finished) or n != len(durations)):
            raise RuntimeError("Số lượt hoặc số người dùng không khớp.")
        return {
            "users": len(finished), "duration_s": None if warmup else SECONDS,
            "start_unix": started, "drained_unix": ended,
            "requests": n, "errors": stats.num_failures, "error_rate": stats.fail_ratio,
            "p95_ms": sorted(durations)[ceil(n * .95) - 1],
            "locust_binned_p95_ms": stats.get_response_time_percentile(.95),
            "requests_by_user": finished,
        }
    finally:
        runner.quit()


if __name__ == "__main__":
    # Chỉ xác nhận Locust khởi tạo đủ người dùng. Không mở cổng hay gửi tin.
    print(run_window((), None, warmup=False, check_only=True))
