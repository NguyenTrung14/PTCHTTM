"""Hàm chung để TV2 đối chiếu điểm số và thời gian. Mọi độ trễ tính bằng ms."""
from time import perf_counter_ns
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)


def scores(truth, predictions):
    a, b = np.asarray(truth), np.asarray(predictions)
    if not a.size or a.ndim != 1 or a.shape != b.shape or not (
            np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("Cần hai dãy nhãn nhị phân cùng kích thước, không rỗng")
    tn, fp, fn, tp = confusion_matrix(a, b, labels=[0, 1]).ravel()
    return dict(n=len(a), accuracy=accuracy_score(a, b),
                precision=precision_score(a, b, zero_division=0),
                recall=recall_score(a, b, zero_division=0),
                f1=f1_score(a, b, zero_division=0),
                macro_f1=f1_score(a, b, labels=[0, 1], average="macro", zero_division=0),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def timed_ms(fn, x):
    start = perf_counter_ns()
    fn(x)
    return (perf_counter_ns() - start) / 1e6


def percentile95(samples):
    return float(np.percentile(samples, 95, method="linear"))


def latency(fn, items, warmup=30):
    """Dự đoán đồng bộ từng tin. Đầu vào xác thực đã được chuẩn hóa chung."""
    for i in range(warmup):
        fn(items[i % len(items)])
    times = [timed_ms(fn, x) for x in items]
    return percentile95(times), times


def choose(candidates):
    """So sánh số thực trước khi làm tròn. Hòa cả hai chỉ số thì giữ thứ tự nhập."""
    return min(candidates, key=lambda r: (-float(r["macro_f1"]), float(r["p95_ms"])))
