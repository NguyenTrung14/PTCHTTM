"""B4. Chặn dựng ảnh nếu sai hợp đồng. Gọi từ gốc kho bằng python -m ops.ci."""
import os
import subprocess
import sys
from pathlib import Path

def main():
    # Chỉ chạy các ca độc lập với dữ liệu trên GitHub. Có UCI thật tại máy thì chạy toàn bộ test_api.
    cases = ["tests/test_api.py"] if Path(os.getenv("TV3_UCI", "")).is_file() else [
        "tests/test_api.py::test_" + name for name in ("limits","empty_text","malformed","access_and_store")
    ]
    cmd = [sys.executable, "-B", "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider",
           *cases, "tests/test_tv4.py"]
    result = subprocess.run(cmd, env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"})
    print("BUILD BLOCKED" if result.returncode else "TESTS PASSED - BUILD ALLOWED")
    return result.returncode

if __name__ == "__main__":
    sys.exit(main())
