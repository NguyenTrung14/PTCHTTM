"""Dùng git cục bộ và bản sao tách biệt, không tạo remote hay đụng vào nhánh nhóm."""
import os
from pathlib import Path
import subprocess
import tempfile
import sys
from datetime import datetime
import shutil

def main():
    repo = Path(__file__).resolve().parents[1]
    out = repo / "evidence" / datetime.now().strftime("B4-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="tv4-b4-") as name:
        temp = Path(name)
        for item in ["app", "tests", ".streamlit", ".github"]:
            shutil.copytree(repo/item, temp/item, ignore=shutil.ignore_patterns("__pycache__", "secrets.toml"))
        (temp/"ops").mkdir()
        for item in ["ops/ci.py", "ops/__init__.py", "ops/requirements-ci.txt", "Dockerfile",
                     "requirements-lock.txt", "pytest.ini", ".dockerignore", ".gitignore"]:
            shutil.copyfile(repo/item, temp/item)
        def git(*args):
            return subprocess.check_output(["git","-c","core.autocrlf=false","-c","commit.gpgsign=false",*args],
                                           cwd=temp, encoding="utf-8").strip()
        git("init","-q","-b","main")
        git("add",".")
        git("commit","-qm","B4 baseline")
        main = git("rev-parse","HEAD")
        git("switch","-qc","tv4-b4-check")
        target = temp/"tests"/"test_tv4.py"
        original = target.read_bytes()
        if original.count(b"response.status_code == 200") != 1:
            raise RuntimeError("Cần xác nhận lại điều kiện /health trước khi chạy.")
        for stage in ("fail","pass"):
            # Đảo điều kiện trên phản hồi thật, không tạo phản hồi mẫu.
            target.write_bytes(original.replace(b"response.status_code == 200",b"response.status_code != 200")
                               if stage=="fail" else original)
            git("commit","-qam", "B4 " + stage)
            run = subprocess.run([sys.executable,"-B","-m","ops.ci"],cwd=temp,stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,env={**os.environ,"PYTHONUTF8":"1"})
            code = run.returncode
            log = [datetime.now().astimezone().isoformat(), "local Git only", "main="+main,
                   "branch="+git("branch","--show-current"),"commit="+git("rev-parse","HEAD"),
                   "python -B -m ops.ci",run.stdout.decode("utf-8").strip(),"exit="+str(code)]
            (out/(stage+".txt")).write_text("\n".join(log)+"\n",encoding="utf-8")
            print(*log,sep="\n")
            if stage=="fail" and (code!=1 or b"test_health_offline" not in run.stdout):
                raise RuntimeError("Không xác nhận được ca sai.")
            if stage=="pass" and (code or git("diff", "main", "HEAD") or git("rev-parse","main")!=main):
                raise RuntimeError("Chưa về đúng mã ban đầu.")
        print("Đã xác minh nhánh chính không thay đổi. Kiểm tra Docker riêng.")
if __name__=="__main__":
    main()
