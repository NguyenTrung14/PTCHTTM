"""C4/D6. Chỉ chạy trong kho đã rà, không đẩy ảnh hay sao chép tin vào nhật ký."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from app import team
from app.sources import read_approved
from ops import smoke
from ops.model_adapter import snapshot

ROOT = Path(__file__).resolve().parents[1]
def stamp():
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")

def run(*cmd, env=None, echo=False):
    result = subprocess.run(cmd, cwd=ROOT, env=env, check=True,
                            stdout=None if echo else subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    return "" if echo else result.stdout.strip()

def write_json(path, body):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)

def image_id(tag):
    return run("docker","image","inspect","--format","{{.Id}}",tag)

def require(ok, note):
    if not ok:
        raise ValueError(note)

def revision():
    sha = run("git","rev-parse","HEAD")
    require(re.fullmatch("[0-9a-f]{40}",sha) and not run("git","status","--porcelain"),
            "Cần commit sạch đã rà soát")
    # Không để tệp bị gitignore trong phần mã được đóng gói.
    for name in ("Dockerfile",".dockerignore","compose.yaml","requirements-lock.txt",".streamlit/config.toml",
                 "app","ops","tests",".github/workflows"):
        require(bool(run("git","ls-files","--",name)),"Có phần mã nằm ngoài commit")
    ignored=run("git","ls-files","--others","--ignored","--exclude-standard","--","app","ops").splitlines()
    require(all("__pycache__/" in p and p.endswith(".pyc") for p in ignored),
            "Có tệp bị bỏ qua trong mã nguồn")
    return sha

def check_keys():
    a,b=os.getenv("TV3_ADMIN_TOKEN",""),os.getenv("TV3_REVIEWER_TOKEN","")
    require(a!=b and all(k and k.isascii() and k.isprintable() and k==k.strip() for k in (a,b)),
            "Thiếu hai khóa riêng hợp lệ")

def authorize(home, sha):
    env=os.environ
    decision=team.read_json(home.parent/"approval.json")
    require(env.get("GITHUB_ACTIONS")=="true" and env.get("GITHUB_EVENT_NAME")=="push"
            and env.get("GITHUB_REF_PROTECTED","").lower()=="true"
            and env.get("GITHUB_REF","").startswith("refs/tags/demo-")
            and env["GITHUB_REF"]=="refs/tags/"+decision["tag"]
            and sha==env.get("GITHUB_SHA")==decision["sha"]
            and env.get("GITHUB_REPOSITORY")==decision["repository"]
            and team.IDS==decision["versions"],"Thiếu duyệt đúng kho, thẻ, commit hoặc cặp mô hình")
    check_keys()

class Site:
    def __init__(self, env):
        self.env = env
        self.home = Path(os.environ["TV4_HOME"]).resolve()/env
        require(not self.home.is_relative_to(ROOT), "TV4_HOME phải ngoài kho mã")
        for path in [os.getenv(k) for k in ("TV3_GROUP","TV1_ROOT","TV2_ROOT")]:
            if path:
                require(not self.home.is_relative_to(Path(path).resolve()),"Không ghi vào nguồn nhóm")
        self.project = "tv4-"+env+"-"+hashlib.sha256(str(self.home).casefold().encode()).hexdigest()[:10]
        self.pointer = self.home/"stable.json"
        (self.home/"logs").mkdir(parents=True,exist_ok=True)
        self.logfile = self.home/"logs"/(stamp()+".jsonl")

    def log(self,event,**kw):
        value = {"time":datetime.now().astimezone().isoformat(),"scope":self.env,"event":event,**kw}
        with self.logfile.open("a",encoding="utf-8") as f:
            f.write(json.dumps(value,ensure_ascii=False)+"\n")
        print(event, flush=True)

    def saved(self, name):
        require(re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}",name),"Mã bản sai")
        return team.read_json(self.home/name/"release.json")

    def folder(self, rec):
        require(re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}",rec["name"]),"Mã bản sai")
        return self.home/rec["name"]

    def prepare(self, fault):
        sha = revision()
        if self.env=="demo":
            authorize(self.home,sha)
        name = stamp()
        folder=self.home/name
        meta=snapshot(folder)
        (folder/"assets").mkdir()
        if os.getenv("TV4_CATALOG"):
            catalog = Path(os.environ["TV4_CATALOG"]).resolve()
            require(bool(read_approved(catalog)), "Danh mục duyệt rỗng")
            shutil.copyfile(catalog/"approved.jsonl",folder/"assets/approved.jsonl")
            require(read_approved(folder/"assets")==read_approved(catalog),"Danh mục thay đổi")
            meta["sha256"]["assets/approved.jsonl"]=team.sha(folder/"assets/approved.jsonl")
        shutil.copyfile(ROOT/"ops/prometheus.yml",folder/"prometheus.yml")
        compose = (ROOT/"compose.yaml").read_text(encoding="utf-8")
        if fault:
            require(self.env=="lab" and compose.count("TV2_ROOT: /models/tv2")==1, "Chỉ gây lỗi tại lab")
            compose=compose.replace("TV2_ROOT: /models/tv2","TV2_ROOT: /unavailable")
        (folder/"compose.yaml").write_text(compose,encoding="utf-8")
        for fn in ("prometheus.yml","compose.yaml"):
            meta["sha256"][fn]=team.sha(folder/fn)
        tag=f"tv4-int14151:{sha}-{name}"
        self.log("build",commit=sha,tag=tag,fault=fault)
        run("docker","build","--label","org.opencontainers.image.revision="+sha,
            "--label","tv4.release="+name,"--tag",tag,".",echo=True)
        rec = dict(name=name,sha=sha,image=tag,image_id=image_id(tag),fault=fault,**meta)
        write_json(folder/"release.json",rec)
        self.log("prepared",release=name,versions=rec["versions"],image_id=rec["image_id"])
        return rec

    def compose(self,rec,*args,echo=False):
        folder=self.folder(rec)
        ports=dict(zip(("API_PORT","UI_PORT","PROM_PORT"),map(str,smoke.PORTS[self.env])))
        e={**os.environ,**ports,"TV4_IMAGE":rec["image"],"COMPOSE_DISABLE_ENV_FILE":"1"}
        return run("docker","compose","-p",self.project,"-f",str(folder/"compose.yaml"),*args,env=e,echo=echo)

    def verify(self,rec):
        folder=self.folder(rec)
        require(not rec["fault"] or self.env=="lab","Lỗi thử bị cấm trong demo")
        files={f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
        require(files==set(rec["sha256"])|{"release.json"},"Thiếu hoặc thừa tệp trong bản đã khóa")
        for path,digest in rec["sha256"].items():
            require((folder/path).resolve().is_relative_to(folder) and team.sha(folder/path)==digest,
                    "Bản lưu lệch SHA-256")
        require(image_id(rec["image"])==rec["image_id"],"Sai ảnh Docker")
        self.compose(rec,"config","--quiet")

    def probe(self,rec,ten=False):
        for service in ("api","ui"):
            container=self.compose(rec,"ps","-q",service)
            require(container and run("docker","inspect","--format","{{.Image}}",container)==rec["image_id"],
                    "Sai ảnh trong container")
        result=smoke.check(self.env,self.folder(rec),rec["versions"],ten)
        self.log("checked",release=rec["name"],image_id=rec["image_id"],**result)
        return result["flags"]

    def start(self,rec,ten=False):
        if self.env=="demo":
            check_keys()
        self.verify(rec)
        self.compose(rec,"up","-d","--no-build","--force-recreate",echo=True)
        return self.probe(rec,ten)

    def sqlite_proof(self,rec,limit=None):
        # Chỉ đọc trong lab. Băm các dòng đã có theo rowid, không xuất từng bản ghi.
        require(self.env=="lab","Chỉ kiểm tra SQLite của lab")
        script = """import sqlite3, hashlib, json, sys
with sqlite3.connect('file:/state/tv3.sqlite3?mode=ro',uri=True) as db:
    n=db.execute('SELECT COUNT(*) FROM messages').fetchone()[0]
    rows=db.execute('SELECT * FROM messages ORDER BY rowid LIMIT ?', (int(sys.argv[1]),))
    h=hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row).encode())
    print(json.dumps(dict(total=n,prior_digest=h.hexdigest(),integrity=db.execute('PRAGMA integrity_check').fetchone()[0])))
"""
        return json.loads(self.compose(rec,"exec","-T","api","python","-c",script,str(limit or -1)))

    def deploy(self,stable,drill=False):
        baseline=None
        if stable:
            self.verify(stable)
        if drill:
            require(self.env=="lab" and stable, "Cần bản lab ổn định")
            baseline=self.probe(stable,True)
            before=self.sqlite_proof(stable)
            self.log("sqlite_before",**before)
        trial=self.prepare(drill)
        try:
            self.start(trial)
            require(not drill, "Lỗi chủ đích không xuất hiện")
        except Exception as exc:
            observed=isinstance(exc,smoke.NotReady)
            self.log("candidate_failed",error=type(exc).__name__,health_rejected=observed)
            if not stable:
                self.log("no_stable_stop")
                self.compose(trial,"down",echo=True)
                raise
            self.log("restore",release=stable["name"],image_id=stable["image_id"],versions=stable["versions"])
            try:
                restored=self.start(stable,drill)
            except Exception:
                self.log("restore_failed_stop")
                self.compose(stable,"stop",echo=True)
                raise
            if not drill:
                self.log("restored_after_failure")
                raise
            hits=sum(restored.get(k)==flags for k,flags in baseline.items())
            require(observed and hits==len(baseline)==10 and trial["image_id"]!=stable["image_id"],
                    "Chưa chứng minh đúng lỗi, ảnh hoặc 10 cặp cờ")
            self.log("rollback_verified",matches=hits,restored_image=stable["image_id"],
                     versions=stable["versions"],fault=False)
            repeat=self.start(stable,True)
            require(repeat==baseline, "Khác kết quả sau triển khai lại")
            after=self.sqlite_proof(stable,before["total"])
            self.log("sqlite_after",**after)
            require(before["integrity"]==after["integrity"]=="ok" and
                    before["prior_digest"]==after["prior_digest"] and after["total"]>=before["total"]+20,
                    "Cần kiểm tra tính toàn vẹn của dữ liệu cũ")
            self.log("redeploy_verified",matches=len(repeat),fault=False)
            return
        write_json(self.pointer,{"current":trial["name"],"previous":stable["name"] if stable else None})
        self.log("stable",release=trial["name"],meaning="technical smoke only")

    def act(self,action):
        state=team.read_json(self.pointer) if self.pointer.exists() else {}
        current=self.saved(state["current"]) if state else None
        if current:
            require(not current["fault"], "Bản lưu đang bật lỗi")
        if action in ("deploy","drill"):
            self.deploy(current,action=="drill")
        elif current:
            if action=="stop":
                self.compose(current,"down",echo=True)
                self.log("stopped_volumes_retained")
            elif action=="check":
                self.verify(current)
                self.probe(current)
            elif action=="restart":
                self.start(current)
            elif action=="rollback":
                require(state.get("previous"),"Chưa có bản trước đó")
                old=self.saved(state["previous"])
                require(not old["fault"],"Không dùng ảnh gây lỗi")
                try:
                    self.start(old)
                except Exception:
                    self.start(current)
                    raise
                write_json(self.pointer,{"current":old["name"],"previous":current["name"]})
                self.log("manual_rollback",release=old["name"])
        else:
            raise ValueError("Chưa có bản ổn định")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["deploy","drill","restart","stop","rollback","check"])
    p.add_argument("--env",choices=smoke.PORTS,required=True)
    args=p.parse_args()
    if not os.getenv("TV4_HOME"):
        p.error("Đặt TV4_HOME ở ngoài kho mã")
    if args.action=="drill" and args.env!="lab":
        p.error("Không gây lỗi trên demo")
    site=Site(args.env)
    lock=site.home/"running.lock"
    print("Log",site.logfile)
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        site.act(args.action)
    except Exception as exc:
        site.log("aborted",error=type(exc).__name__)
        print("Dừng.",type(exc).__name__,str(exc) if type(exc) is ValueError else "Kiểm tra cấu hình và nhật ký.",file=sys.stderr)
        return 1
    finally:
        lock.unlink(missing_ok=True)
    return 0

if __name__=="__main__":
    sys.exit(main())
