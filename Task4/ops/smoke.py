"""Kiểm tra HTTP chỉ trên loopback. Đọc 5 SMS và 5 OLID từ danh sách C3 đã khóa."""
from http.client import HTTPConnection, HTTPException
import json
import csv
import time
from uuid import UUID
from urllib.parse import urlencode

PORTS = {"lab": (18000, 18501, 19090), "demo": (8000, 8501, 9090)}
TASKS = ("spam", "offensive")

def request(port, path, payload=None, raw=False):
    conn = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        data = None if payload is None else json.dumps(payload).encode()
        conn.request("GET" if data is None else "POST", path, body=data,
                     headers={"Content-Type":"application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} trên cổng {port}")
        return body if raw else json.loads(body)
    finally:
        conn.close()

def ready(env, versions, timeout=210):
    api, ui, prom = PORTS[env]
    deadline = time.monotonic() + timeout
    while True:
        try:
            data = request(api, "/health")
            if data.get("ready") is not True or any(data[t] != {"ready":True,"version":versions[t]} for t in TASKS):
                raise NotReady("API chưa sẵn sàng hoặc lệch phiên bản")
            if request(ui, "/_stcore/health", raw=True).strip()!=b"ok":
                raise OSError()
            metric = request(prom, "/api/v1/query?"+urlencode({"query":'up{job="tv3",instance="api:8000"}'}))
            values = metric["data"]["result"]
            if len(values)==1 and float(values[0]["value"][1])==1:
                return data
        except (HTTPException, OSError, RuntimeError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("Kiểm tra API, Streamlit hoặc Prometheus")
        time.sleep(1)

class NotReady(ValueError):
    pass

def samples(folder):
    with (folder/"tv2/evidence/reload_validation.csv").open(encoding="utf-8-sig",newline="") as fp:
        refs = list(csv.DictReader(fp))
    batch = {}
    for task in TASKS:
        ids = [row["id"] for row in refs if row["task"] == task][:5]
        with (folder/f"tv1/data/splits/{task}_validation.csv").open(encoding="utf-8-sig",newline="") as fp:
            rows = {r["id"]:r["text"].strip() for r in csv.DictReader(fp) if r["id"] in ids}
        batch.update((k,rows[k]) for k in ids)
    if len(batch)!=10 or len(set(batch.values()))!=10 or any(not 1<=len(s)<=500 for s in batch.values()):
        raise ValueError("Bộ đối chiếu C3 không hợp lệ")
    return batch

def check(env, folder, versions, ten=False):
    health = ready(env, versions)
    flags, seen = {}, set()
    for key, text in samples(folder).items():
        item = request(PORTS[env][0], "/predict", {"text":text})
        uid = UUID(item["message_id"])
        if (uid in seen or set(item)!={"message_id","spam","offensive","spam_version","offensive_version"}
            or any(type(item[t]) is not bool or item[t+"_version"]!=versions[t] for t in TASKS)):
            raise ValueError("Phản hồi sai hợp đồng")
        seen.add(uid)
        flags[key] = {t:item[t] for t in TASKS}
        if not ten:
            break
    return {"health":health, "ui":"ok", "prometheus_up":1, "flags":flags}
