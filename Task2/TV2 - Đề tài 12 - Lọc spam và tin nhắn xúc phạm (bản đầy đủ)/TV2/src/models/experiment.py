"""Chạy B1 (đóng gói), B2, C1 liên tiếp trên một máy. Không chạy C2."""
from argparse import ArgumentParser
from pathlib import Path
from .train import package_classical, run_job
from ..evaluation.compare import compare


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tv1", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(args.tv1.resolve()):
        raise ValueError("Chọn thư mục kết quả riêng ngoài TV1")
    if any((root / sub).exists() for sub in ("artifacts", "evidence", "registry", "trials")):
        raise FileExistsError("Cần thư mục chạy mới. Không ghi đè kết quả đã có.")
    package_classical(args.tv1, root)
    for model in ["bi_gru", "distilbert"]:
        for task in ["spam", "offensive"]:
            for smoke in [True, False]:
                folder = root / ("evidence/smoke" if smoke else "artifacts") / f"{task}_{model}"
                run_job(args.tv1, task, model, folder, args.base, args.device, smoke=smoke)
    decision, issues = compare(args.tv1, root)
    if issues:
        raise SystemExit(issues)
    print("C1", {t:r["selected"] for t,r in decision["tasks"].items()})


if __name__ == "__main__":
    main()
