"""A6. Điểm theo nhãn 0, 1 và độ trễ suy luận đồng bộ, tương thích B1."""
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def scores(truth, pred):
    """Lớp 1 là spam hoặc OFF. Mẫu số bằng 0 cho điểm 0, luôn tính đủ 2 lớp."""
    y, p = np.asarray(truth), np.asarray(pred)
    if (y.ndim != 1 or y.size == 0 or y.shape != p.shape
            or not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all()):
        raise ValueError("Cần hai dãy 0/1 cùng độ dài, không rỗng")
    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    f0, f1 = map(float, f1_score(y, p, labels=[0, 1], average=None, zero_division=0))
    return dict(n=len(y), accuracy=(tn + tp) / len(y), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=f1, f1_0=f0, f1_1=f1, macro_f1=(f0 + f1) / 2,
                tn=tn, fp=fp, fn=fn, tp=tp, confusion_matrix=cm.tolist())


def percentile95(samples):
    values = np.asarray(samples, dtype=float)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or (values < 0).any()):
        raise ValueError("Độ trễ cần là dãy số hữu hạn, không âm và không rỗng")
    return float(np.percentile(values, 95, method="linear"))


def timed_ms(fn, x):
    start = perf_counter_ns()
    fn(x)
    return (perf_counter_ns() - start) / 1e6


def latency(fn, items, warmup=30):
    """B1/B2 đo từ văn bản đã chuẩn hóa. C6 truyền vector thay cho văn bản."""
    items = list(items)
    if not items or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("Cần ít nhất một mẫu và số lượt làm nóng nguyên không âm")
    for i in range(warmup):
        fn(items[i % len(items)])
    times = [timed_ms(fn, x) for x in items]
    return percentile95(times), times
