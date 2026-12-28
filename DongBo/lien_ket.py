"""Một điểm chạy ở thư mục có đủ Task1, Task2, Task3, Task4."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
from datetime import datetime

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bang_chung import common_files, csv_bytes, joined, require, sha
from data_link import verify_data
from chuan_hoa import verify_normalization

def configure(root):
    tv1=root/"Task1/smart-spam-filter"
    tv3,tv4=root/"Task3",root/"Task4"
    tv2s=[p.parent.parent for p in (root/"Task2").glob("**/TV2/evidence/versions.json")
          if (p.parent.parent/"registry").is_dir()]
    require(len(tv2s)==1,"Cần đúng một bản đầy đủ Task2 có TV2/evidence/versions.json và registry.")
    tv2=tv2s[0]
    for folder in (tv1,tv2,tv3,tv4):
        require(folder.is_dir() and folder.resolve().is_relative_to(root),"Kiểm tra đường dẫn "+folder.name)
    # Chỉ cấu hình tiến trình hiện tại và con của nó. Không đặt biến hệ thống.
    base=Path(os.environ["LOCALAPPDATA"])/"PTCHTTM/Chung"
    os.environ.update(TV3_GROUP=str(root), TV1_ROOT=str(tv1), TV2_ROOT=str(tv2),
        TV3_LOADER="app.team",TV3_UCI=str(tv1/"data/raw/sms.zip"),
        TV3_DATA=str(base/"data"),TV3_ASSETS=str(tv3/"assets"),TV3_API="http://127.0.0.1:8000",
        PYTHONSAFEPATH="1",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
        ANONYMIZED_TELEMETRY="False",STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for key in ("TV3_ADMIN_TOKEN","TV3_REVIEWER_TOKEN"):
        os.environ.pop(key,None)
    for name in ("approved.jsonl","boundaries.jsonl","lookup_cases.json","functional.json"):
        a,b=tv3/"assets"/name,tv4/"assets"/name
        require(not b.exists() or (a.is_file() and sha(a)==sha(b)),
                f"{name} trong Task4 khác nguồn chung Task3/assets. Hãy kiểm tra với TV1, TV3.")
    # Ưu tiên đúng app của TV3, lấy ops từ TV4. Giữ thư viện đã cài của TV2.
    roots=[str(tv3),str(tv4)]
    sys.path[0:0]=roots
    os.environ["PYTHONPATH"]=os.pathsep.join(roots+list(filter(None,os.environ.get("PYTHONPATH","").split(os.pathsep))))
    return tv1,tv2,tv3,tv4

def collect(root,paths):
    tv1,tv2,tv3,tv4=paths
    shared=common_files(tv3,tv4)
    from app import team
    from ops import audit_models
    require(Path(team.__file__).resolve()==tv3/"app/team.py" and
            Path(audit_models.__file__).resolve()==tv4/"ops/audit_models.py","Trùng gói app hoặc ops.")
    report=audit_models.audit()
    data=verify_data(tv1,tv2)
    require(report["versions"]==data["versions"]==team.IDS and
            report["dataset_id"]==data["dataset_id"]==team.DATASET and
            all(data["tasks"][task]["labels"]==team.LABELS[task] for task in team.IDS),
            "Sai nhãn hoặc phiên bản giữa bốn thư mục.")
    data["normalization"]=verify_normalization(*paths)
    data["paths"]={f"Task{i}":p.relative_to(root).as_posix() for i,p in enumerate(paths,1)}
    data["contract"]={"inputs":"Task1/smart-spam-filter/data/manifest.json",
        "models":data["paths"]["Task2"]+"/evidence/versions.json",
        "api":"Task3/app/main.py","ops":"Task4/ops","loader":"app.team","assets":"Task3/assets",
        "local_state":"%LOCALAPPDATA%/PTCHTTM/Chung/data",
        "known_label":"Only the source task, empty field means unknown",
        "source_key":"task + source_id","prediction_key":"message_id",
        "api_fields":["message_id","spam","offensive","spam_version","offensive_version"]}
    data["tv4_files_verified"]=report["files_verified"]
    data["tv3_tv4_sha256"]=shared
    data["inputs_sha256"]={p.relative_to(root).as_posix():sha(p) for p in (
        tv1/"data/manifest.json",tv1/"models/catalog.json",tv2/"evidence/c1_approved.json",
        tv2/"evidence/versions.json",tv2/"evidence/report_sources.json",tv4/"ops/tv4-model-files.json")}
    data["validation"]=report["validation"]
    data["onnx_rf_only"]=report["onnx"]
    return data,report

def build(root,paths,data,report):
    cases,metrics,logs,validation=joined(root,*paths,report)
    files={"doi_chieu_20.csv":csv_bytes(cases),"diem_validation.csv":csv_bytes(metrics),
           "lien_ket_validation.csv":csv_bytes(validation)}
    index=dict(data,evidence_sha256=logs,paired=len(cases),
               validation_ids=len(validation), predictions=sum(row["n"] for row in metrics),
               tables_sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files["du_lieu_chung.json"]=(json.dumps(index,indent=2,ensure_ascii=False,sort_keys=True,
                                         allow_nan=False)+"\n").encode("utf-8")
    return files,cases,metrics,validation

def synchronize(folder,files,write):
    # So sánh theo byte. Không thay đổi mốc sửa tệp khi dữ liệu không đổi.
    folder.mkdir(exist_ok=True) if write else None
    changed=[]
    for name,body in files.items():
        path=folder/name
        require(not path.is_symlink() and path.resolve().parent==folder.resolve(),"Đường dẫn đầu ra không an toàn.")
        if path.is_file() and path.read_bytes()==body:
            continue
        changed.append(name)
        if write:
            with tempfile.NamedTemporaryFile(dir=folder,delete=False,suffix=".tmp") as f:
                f.write(body)
                stage=Path(f.name)
            try:
                stage.replace(path)
            finally:
                stage.unlink(missing_ok=True)
    if write:
        print("Đồng bộ:",", ".join(changed) if changed else "không có thay đổi.")
    else:
        require(not changed,"Bảng liên kết thiếu hoặc đã cũ: "+", ".join(changed)+". Chạy PTCHTTM.cmd dongbo.")
    require(all((folder/k).read_bytes()==v for k,v in files.items()),"Không xác nhận được bảng liên kết.")

def child(cwd,mod,*args):
    code=subprocess.call([sys.executable,"-B","-m",mod,*args],cwd=cwd)
    if code:
        raise SystemExit(code)

def local_ports_free():
    for port in (8000,8501):
        with socket.socket() as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1",port))==0:
                raise ValueError(f"Cổng {port} đang được dùng. Nếu đã mở ứng dụng, vào http://127.0.0.1:8501, "
                                 "hoặc dừng đúng phiên bằng Ctrl+C trước khi chạy lại.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["kiemtra","dongbo","diem","mau","chay","test","doichieu",
                                           "thumay","phanhoi"],nargs="?",default="chay")
    parser.add_argument("source_id",nargs="?")
    args=parser.parse_args()
    action=args.command
    if (action=="mau") != (args.source_id is not None):
        parser.error("Cú pháp tra cứu: PTCHTTM.cmd mau olid-17779")
    root=HERE.parent
    paths=configure(root)
    tv1,tv2,tv3,tv4=paths
    print("Đang đối chiếu nguồn, tập chia, phiên bản và mã ứng dụng…")
    data,report=collect(root,paths)
    print(f"{data['dataset_id']} | {data['normalization']['total']} dòng train + validation khớp | "
          f"{len(data['tv3_tv4_sha256'])} tệp chung | {data['tv4_files_verified']} tệp đã khóa")
    print("Spam",data["versions"]["spam"],"  Xúc phạm",data["versions"]["offensive"])
    if action=="doichieu":
        print("Dùng API và SQLite tạm. Biên bản lưu tại Task4/evidence.")
        (tv4/"evidence").mkdir(exist_ok=True)
        child(tv4,"app.integration")
    files,cases,metrics,validation=build(root,paths,data,report)
    synchronize(HERE,files,action in ("dongbo","doichieu","chay"))
    print(f"Đã đối chiếu {len(cases)} ID C3 với Task3 và Task4. "
          f"Đã ghép {len(validation)} mã validation và {len(metrics)} dòng điểm.")
    if action in ("kiemtra","dongbo","doichieu"):
        print("ĐẠT. Không chấm test hoặc dùng dữ liệu mô phỏng.")
        return
    if action=="mau":
        row=next((r for r in validation if r["source_id"]==args.source_id),None)
        require(row is not None,"ID không nằm trong validation. Xem DongBo/lien_ket_validation.csv.")
        print(row["source_id"],row["source"],"· validation")
        for task in data["versions"]:
            val=row[task+"_true"]
            tag=next((k for k,v in data["tasks"][task]["labels"].items() if v==val),"chưa biết")
            flag=row["tv4_"+task]
            status="chưa có biên bản C5" if flag=="" else str(flag)+" (Task3 = Task4)"
            print(task,"| nhãn nguồn",tag,"| cờ API",status)
        print("Dự đoán trên tác vụ",row["task"],"của mẫu này:")
        for model in ("svm","rf","bi_gru","distilbert"):
            print(" ",model,row[model])
    elif action=="diem":
        print("Tác vụ       Mô hình       n     Macro-F1   p95 (ms)  C1")
        for r in metrics:
            print(f"{r['task']:12} {r['model']:12} {r['n']:5}  {r['macro_f1']:9.4f}  {r['p95_ms']:9.4f}  "
                  +("chọn" if r['selected'] else ""))
        print("p95 ở đây là của từng mô hình trên validation, không phải p95 của API.")
    elif action=="test":
        child(tv4,"app.check")
    elif action=="phanhoi":
        from feedback_link import export_feedback
        state=Path(os.environ["TV3_DATA"])
        out=state.parent/"batches"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        result=export_feedback(state, tv3/"assets",tv1,tv2,data["versions"],out)
        print(result["reason"])
        if result["state"]=="ready":
            print("Số phản hồi đủ điều kiện:",result["count"],"·",out)
        else:
            print("CHỜ ĐẦU VÀO. Không tạo lô phản hồi.")
            return 2
    elif action in ("chay","thumay"):
        local_ports_free()
        print("Giao diện http://127.0.0.1:8501  |  API http://127.0.0.1:8000/health")
        if action=="chay":
            print("Nhập hai khóa ASCII khác nhau khi được hỏi. Enter để tắt từng quyền. Ctrl+C để dừng.")
            child(tv3,"app.run")
        else:
            with tempfile.TemporaryDirectory() as scratch:
                os.environ["TV3_DATA"]=scratch
                child(tv3,"app.run","--check")
    return 0

if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Đã dừng theo yêu cầu.")
        sys.exit(130)
    except ModuleNotFoundError as exc:
        print("Thiếu thư viện",exc.name,"· kiểm tra Python và Task4/requirements-lock.txt.",file=sys.stderr)
        sys.exit(1)
    except (OSError,KeyError,ValueError,RuntimeError,TypeError,ImportError) as exc:
        print("Dừng kiểm tra:",str(exc) if type(exc) is ValueError else type(exc).__name__,
              "· kiểm tra bốn thư mục, phiên bản và quyền đọc ghi.",file=sys.stderr)
        sys.exit(1)
