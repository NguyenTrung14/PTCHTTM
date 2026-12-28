"""Kiểm tra chéo biên bản cục bộ ngày 24/12. Không kết luận nghiệm thu thay nhóm."""
from pathlib import Path
import json
from app import team

BASE = Path(__file__).resolve().parents[1]
DIR = BASE/"evidence"

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def read_log(name):
    with (DIR/name).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def verify():
    manifest=team.read_json(DIR/"C4-release.json")
    deploy=read_log("C4-lab.jsonl")
    drill=read_log("D6-lab.jsonl")
    check(all(r["scope"]=="lab" for r in deploy+drill),"Sai môi trường")
    check([r["event"] for r in deploy]==["build","prepared","checked","stable"],"Thiếu nhật ký C4")
    check(manifest["fault"] is False and manifest["versions"]==team.IDS and manifest["sha"]==deploy[0]["commit"]
          and deploy[-1]["release"]==manifest["name"],"Sai mã C4")
    sequence=["checked","sqlite_before","build","prepared","candidate_failed","restore","checked",
              "rollback_verified","checked","sqlite_after","redeploy_verified"]
    check([r["event"] for r in drill]==sequence,"Thiếu bước D6")
    check(drill[2]["fault"] and drill[3]["image_id"]!=manifest["image_id"] and
          drill[4]["health_rejected"] and drill[5]["image_id"]==manifest["image_id"] and
          drill[5]["versions"]==manifest["versions"],"Sai điều kiện khôi phục")
    for r in (deploy[2],drill[0],drill[6],drill[8]):
        check(r["image_id"]==manifest["image_id"] and r["health"]["ready"] is True and
              r["prometheus_up"]==1 and r["ui"]=="ok" and all(
              r["health"][k]=={"ready":True,"version":v} for k,v in team.IDS.items()),"Sai bản hoặc dịch vụ")
    flags=drill[0]["flags"]
    check(len(flags)==10 and flags==drill[6]["flags"]==drill[8]["flags"] and
          all(set(x)==set(team.IDS) and all(type(f) is bool for f in x.values()) for x in flags.values()),
          "Lệch cặp cờ")
    check(all(drill[i]["fault"] is False and drill[i]["matches"]==10 for i in (7,10)),
          "Chưa tắt lỗi hoặc chưa khớp")
    check(drill[1]["integrity"]==drill[9]["integrity"]=="ok" and drill[1]["prior_digest"]==drill[9]["prior_digest"]
          and drill[9]["total"]>=drill[1]["total"]+20,"SQLite không toàn vẹn")
    pairs=[]
    for name in ("C5-20261224-181815-356718.md","C5-20261224-182229-072050.md"):
        raw=(DIR/name).read_text(encoding="utf-8")
        check(all(code in raw for code in team.IDS.values())
              and manifest["sha256"]["tv2/evidence/reload_validation.csv"] in raw,"Lệch bộ C3")
        rows=[list(map(str.strip,line.strip("| ").split("|"))) for line in raw.splitlines()
              if line.startswith(("| sms-","| olid-"))]
        check(len(rows)==20 and len({row[1] for row in rows})==20 and
              all(row[2:4]==row[4:6] and set(row[4:6])<={"True","False"} and row[6]=="True" for row in rows),
              "Lệch bảng C5")
        pairs.append({row[0]:{"spam":row[4]=="True","offensive":row[5]=="True"} for row in rows})
    check(pairs[0]==pairs[1] and len(pairs[0])==20 and all(pairs[0][k]==v for k,v in flags.items()),
          "C5 và D6 lệch nhau")
    report=team.read_json(BASE/"reports/TV4/01-doi-chieu.json")
    for name,v in team.IDS.items():
        check(report["validation"][name]["models"]["distilbert"]["model_id"]==v,"Phiên bản báo cáo sai")
    print(json.dumps(dict(scope="lab",C5_pairs=len(pairs[0]),restored_pairs=len(flags),
                          prior_rows=drill[1]["total"],final_rows=drill[9]["total"],
                          versions=team.IDS,commit=manifest["sha"],image=manifest["image_id"]),indent=2))

if __name__=="__main__":
    verify()
