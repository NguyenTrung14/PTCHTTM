"""A4. Chạy ONNX bằng đúng một vector TV1, kiểm tra ChromaDB cục bộ rỗng."""
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile

from app import team
from app.retrieval import _open_store, _vectorizer

def cmd(*args):
    try:
        p = subprocess.run(args,capture_output=True,encoding="utf-8",errors="replace",timeout=20)
        return p.stdout.strip() if not p.returncode else {"exit":p.returncode}
    except (OSError,subprocess.TimeoutExpired) as exc:
        return type(exc).__name__

def main():
    import onnxruntime as ort
    from ops.model_adapter import verify
    meta = verify()
    now = datetime.now().astimezone()
    report = {"at":now.isoformat(),"os":platform.platform(),"cpu":platform.processor(),
              "logical_cpus":os.cpu_count(),"free_disk_MiB":shutil.disk_usage(".").free//2**20,
              "python":platform.python_version(),"git":cmd("git","--version"),
              "docker_client":cmd("docker","--version"),"docker_engine":cmd("docker","version","--format","{{.Server.Version}}"),
              "compose":cmd("docker","compose","version"),"libraries":{k:version(k) for k in
              "onnxruntime chromadb torch transformers mlflow-skinny fastapi scikit-learn uvicorn pytest streamlit pydantic prometheus_client".split()},
              "dataset":meta["dataset_id"],"verified_files":len(meta["sha256"]),"versions":meta["versions"]}
    if os.name=="nt":
        import winreg
        info = (ctypes.c_uint64*8)()
        info[0] = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            report.update(ram_MiB=info[1]//2**20,available_MiB=info[2]//2**20)
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            report["cpu"]=winreg.QueryValueEx(key,"ProcessorNameString")[0]
    with tempfile.TemporaryDirectory() as tmp:
        with _open_store(Path(tmp)/"chroma") as database:
            report["chroma_heartbeat"]=database.heartbeat()>0
            report["chroma_collections"]=database.count_collections()
    model = Path(os.environ["TV1_ROOT"])/"models/spam_rf.onnx"
    digest = team.sha(model)
    if digest!="7ab85d9b7dcda63bee303b6400b7a905259438f5c7a09fab3bb0fda5f4cc2027":
        raise ValueError("Tệp C6 khác bản TV1")
    key = team.CASES["no_flags"]
    x = _vectorizer("spam")[0].transform([team.samples()[key]]).toarray()
    session=ort.InferenceSession(str(model),providers=["CPUExecutionProvider"])
    label=int(session.run(["label"],{"X":x})[0][0])
    report["onnx"]={"id":key,"label":label,"sha256":digest,"providers":session.get_providers()}
    output=Path("evidence")/now.strftime("A4-%Y%m%d-%H%M%S-%f.json")
    output.parent.mkdir(exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print(output)
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
