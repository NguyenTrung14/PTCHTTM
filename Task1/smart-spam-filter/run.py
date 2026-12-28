"""Kiểm tra dữ liệu và kết quả hiện có. Chỉ huấn luyện lại khi chọn rebuild."""
import argparse
from pathlib import Path
from subprocess import run
import sys

ROOT = Path(__file__).resolve().parent


def step(*args):
    print("\n>", sys.executable, *args, flush=True)
    run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Nhóm 8 • TV1 • Hai bộ lọc độc lập")
    parser.add_argument("action", nargs="?", default="check", choices=("check", "rebuild"))
    parser.add_argument("--replace", action="store_true", help="Cho phép tái tạo kết quả cục bộ")
    args = parser.parse_args()
    if args.action == "rebuild":
        if (ROOT / "results/metrics/official_test").exists():
            parser.error("Đã có hồ sơ C2. Hãy tái lập ở bản sao sạch và bảo toàn hồ sơ.")
        if (ROOT / "models/catalog.json").exists() and not args.replace:
            parser.error("Hãy dùng bản sao riêng và --replace nếu muốn thay kết quả hiện có.")
        step("-m", "src.load_data", "--download")
        for module in ("preprocess", "train", "export_onnx", "benchmark", "figures"):
            step("-m", "src." + module)
    step("-m", "src.audit")


if __name__ == "__main__":
    main()
