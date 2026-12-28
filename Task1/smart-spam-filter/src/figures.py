"""Biểu đồ từ số liệu đã ghi. Không chạy lại suy luận hay thay đổi số đo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from .common import DATA, FIGURES, LABELS, METRICS, TASKS, read_csv, read_json
from .load_data import load

INK, NAVY, TEAL, MUTED = "#152f46", "#28587d", "#007a70", "#526b79"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIGURES / (name + ".png"), dpi=170, bbox_inches="tight",
                pad_inches=.18, facecolor="white")
    plt.close(fig)


def benchmark():
    data = read_json(METRICS / "benchmark.json")
    vals = [data[k]["p95_ms"] for k in ("sklearn", "onnx")]
    fig, ax = plt.subplots(figsize=(10, 3.05))
    bars = ax.barh([1, 0], vals, .53, color=[NAVY, TEAL])
    ax.set_yticks([1, 0], ["scikit-learn", "ONNX Runtime"], fontsize=14)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.grid(axis="x", color="#e3e9ed")
    ax.set_title("Độ trễ p95 của Random Forest khi lọc spam (ms)", loc="left",
                 weight="bold", fontsize=16, pad=15)
    ax.bar_label(bars, [f"{v:.3f}".replace(".", ",") for v in vals], padding=9,
                 fontsize=14, weight="bold")
    ax.set_xticks(ax.get_xticks(), [f"{t:g}".replace(".", ",") for t in ax.get_xticks()])
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel(f"Mỗi bản đo {data['per_engine']} lượt trên CPU, mỗi lượt một tin đã mã hóa TF-IDF",
                  labelpad=12, fontsize=12)
    save(fig, "onnx_p95")


def sources():
    manifest = read_json(DATA / "manifest.json")["tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, task, title in zip(axes, TASKS, ("UCI SMS", "OLID A")):
        freq = manifest[task]["raw_counts"]
        names = LABELS[task]
        vals = [freq[k] for k in names]
        bars = ax.barh([1, 0], vals, .55, color=[NAVY, TEAL])
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_yticks([1, 0], names)
        ax.set_xlim(0, 1.57 * max(vals))
        ax.grid(axis="x", color="#e3e9ed")
        ax.bar_label(bars, [f"{n}  ({100*n/sum(vals):.1f}%)".replace(".", ",")
                            for n in vals], padding=6, fontsize=11)
        ax.set_xlabel("Số mẫu trước làm sạch", labelpad=8)
    fig.tight_layout(w_pad=2)
    save(fig, "labels")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, task, title in zip(axes, TASKS, ("UCI SMS", "OLID A")):
        data = list(load(task))
        # Gom đuôi dài vào cột cuối, tránh che phần lớn quan sát.
        bins = np.arange(0, 526, 25)
        lengths = [[min(len(r["text"].strip()), 500) for r in data if r["label"] == label]
                   for label in LABELS[task]]
        ax.hist(lengths, bins=bins, stacked=True, color=[NAVY, TEAL], label=LABELS[task],
                edgecolor="white", linewidth=.65)
        ax.set_xticks([0, 100, 200, 300, 400, 500], ["0", "100", "200", "300", "400", "500+"])
        ax.set_xlabel("Độ dài gốc sau khi bỏ khoảng trắng hai đầu", labelpad=9, fontsize=11)
        ax.set_ylabel("Số tin")
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(axis="y", color="#e3e9ed")
        ax.legend(frameon=False)
    fig.tight_layout(w_pad=2)
    save(fig, "lengths")


def validation():
    rows = read_csv(METRICS / "validation.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    colors = LinearSegmentedColormap.from_list("counts", ["#eef4f7", NAVY])
    for ax, r in zip(axes, rows):
        cm = np.array([int(r[k]) for k in ("tn", "fp", "fn", "tp")]).reshape(2, 2)
        ax.imshow(cm, cmap=colors, vmin=0)
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=17, weight="bold",
                    color="white" if n > .52 * cm.max() else INK)
        ax.set_xticks([0, 1], LABELS[r["task"]])
        ax.set_yticks([0, 1], LABELS[r["task"]])
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        task = "Spam" if r["task"] == "spam" else "Xúc phạm"
        ax.set_title(f"{task}  ·  {r['model'].upper()}", fontsize=13, weight="bold", pad=9)
    fig.suptitle("Ma trận nhầm lẫn trên tập xác thực", weight="bold", fontsize=16)
    fig.tight_layout()
    save(fig, "confusion_validation")


if __name__ == "__main__":
    benchmark()
    sources()
    validation()
