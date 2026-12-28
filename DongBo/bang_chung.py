"""Nối bằng ID nguồn và tên tác vụ. Không dùng UUID của lượt API làm ID nguồn."""
import csv
import hashlib
import io
from pathlib import Path
import re
from uuid import UUID

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def csv_bytes(rows):
    f=io.StringIO(newline="")
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")

def common_files(tv3, tv4):
    def files(folder):
        return {p.relative_to(folder).as_posix():sha(p)
                for pattern in ("app/*.py","tests/*.py",".streamlit/config.toml",
                                 "requirements.txt","requirements-lock.txt","pytest.ini")
                for p in folder.glob(pattern) if p.name!="test_tv4.py"}
    a,b=files(tv3),files(tv4)
    diff=sorted(p for p in a.keys()|b.keys() if a.get(p)!=b.get(p))
    require(not diff,"Task3 và bản đóng gói Task4 lệch tệp: "+", ".join(diff)+". Rà lại trước khi chạy.")
    require("app/team.py" in a and "app/main.py" in a and "app/ui.py" in a, "Thiếu tệp ứng dụng.")
    return a

def c5(folder, expected, versions, c3_hash):
    # Các biên bản chứa mã và cờ, không cần lưu thêm một bản tin.
    reports=sorted(p for p in (folder/"evidence").glob("C5-*.md")
                   if re.fullmatch(r"C5-\d{8}-\d{6}-\d{6}\.md",p.name))
    require(bool(reports),f"{folder.name} chưa có biên bản C5.")
    latest=reports[-1]
    text=latest.read_text(encoding="utf-8-sig")
    require(c3_hash in text and all(f"- {key} {code}\n" in text for key,code in versions.items()),
            f"{folder.name} có biên bản C5 lệch nguồn hoặc phiên bản.")
    checked={}
    uuids=set()
    for line in text.splitlines():
        if not line.startswith(("| sms-","| olid-")):
            continue
        fields=[v.strip() for v in line.strip("| ").split("|")]
        require(len(fields)==7,"Sai cột C5.")
        key,uid,*flags,match=fields
        uid=str(UUID(uid))
        require(key in expected and key not in checked and uid not in uuids and match=="True"
                and set(flags)<={"False","True"} and flags[:2]==flags[2:],
                f"{folder.name} có dòng C5 không nhất quán.")
        uuids.add(uid)
        checked[key]=tuple(int(f=="True") for f in flags[2:])
    require(set(checked)==expected,"Bộ ID C5 khác bộ đối chiếu C3.")
    return checked,latest

def joined(root, tv1, tv2, tv3, tv4, report):
    c3file=tv2/"evidence/reload_validation.csv"
    c3=read_csv(c3file)
    samples={r["id"] for r in c3}
    versions=report["versions"]
    api3,file3=c5(tv3,samples,versions,sha(c3file))
    api4,file4=c5(tv4,samples,versions,sha(c3file))
    require(api3==api4, "Cờ API của Task3 và Task4 khác nhau, cần kiểm tra lại mô hình.")
    scores=[]
    pred={}
    for task,block in report["validation"].items():
        for model,item in block["models"].items():
            source=(tv1/"results/metrics"/f"{task}_{model}_validation.csv" if model in ("svm","rf")
                    else tv2/"artifacts"/f"{task}_{model}"/"predictions.csv")
            rows=read_csv(source)
            by_id={r["id"]:(int(r["true"]),int(r["pred"])) for r in rows}
            require(len(by_id)==len(rows)==block["n"],"ID dự đoán trùng hoặc thiếu.")
            if model in ("svm","rf"):
                b1=read_csv(tv2/"evidence/B1"/source.name)
                require(len(b1)==len(rows) and all(all(x[k]==y[k] for k in ("id","true","pred","latency_ms"))
                            for x,y in zip(rows,b1)), "Dự đoán B1 khác TV1.")
            pred[task,model]=by_id
            scores.append(dict(dataset_id=report["dataset_id"],split="validation",task=task,
                               model=model,selected=int(item["model_id"]==versions[task]),
                               n=block["n"],**item,source=source.relative_to(root).as_posix()))
    by_sample={(r["task"],r["id"]):r for r in c3}
    validation={}
    names=("svm","rf","bi_gru","distilbert")
    for task in versions:
        source=read_csv(tv1/"data/splits"/f"{task}_validation.csv")
        ids={r["id"] for r in source}
        require(all(set(pred[task,m])==ids for m in names),"Lệch tập mã validation.")
        for ref in source:
            key,truth=ref["id"],int(ref["label"])
            require(all(pred[task,m][key][0]==truth for m in names),"Nhãn nguồn không khớp các bảng dự đoán.")
            models={m:pred[task,m][key][1] for m in names}
            row=by_sample.get((task,key))
            # Cờ của API chỉ có trong biên bản C5. Không suy ra từ dự đoán validation.
            tv3_flags=tv4_flags=("","")
            if row is not None:
                tv3_flags,tv4_flags=api3[key],api4[key]
                require(int(row["true"])==truth and
                        int(row["after"])==models["distilbert"]==tv4_flags[("spam","offensive").index(task)],
                        "Kết quả validation, C3 và API không khớp.")
            validation[task,key]=dict(source_id=key, source="UCI SMS" if task=="spam" else "OLID A",
                split="validation",task=task,
                spam_true=truth if task=="spam" else "",offensive_true=truth if task=="offensive" else "",
                **models, tv3_spam=tv3_flags[0],tv3_offensive=tv3_flags[1],
                tv4_spam=tv4_flags[0],tv4_offensive=tv4_flags[1],
                spam_version=versions["spam"],offensive_version=versions["offensive"],
                dataset_id=report["dataset_id"])
    require(len({key for task,key in validation})==len(validation),"Mã nguồn bị trùng giữa hai tác vụ.")
    require(set(by_sample)<=set(validation),"Mã C3 không nằm trong validation.")
    result=[validation[k] for k in by_sample]
    evidence={f.relative_to(root).as_posix():sha(f) for f in (c3file,file3,file4)}
    return result,scores,evidence,list(validation.values())
