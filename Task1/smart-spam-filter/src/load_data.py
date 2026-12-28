"""A1. Tải khi có yêu cầu, kiểm tra đúng bản gốc rồi đọc từng dòng."""
import argparse
import csv
from urllib.request import urlopen
from zipfile import ZipFile
from .common import DATA, LABELS, digest, sha

RAW = DATA / "raw"
SOURCES = {
    "spam": {
        "file": "sms.zip",
        "version": "SMS Spam Collection v.1",
        "official": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "urls": ["https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"],
        "sha256": "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    },
    "offensive": {
        "file": "olid-training-v1.0.tsv",
        "version": "OLID v1.0, training, A",
        "official": "https://sites.google.com/site/offensevalsharedtask/olid",
        "urls": ["https://raw.githubusercontent.com/OceanSnape/OLID/master/olid-training-v1.0.tsv",
                 "https://huggingface.co/datasets/christophsonntag/OLID/resolve/main/data/olid-training-v1.0.tsv"],
        "sha256": "907e186e75876f1a77aeff72c97c988bdcd533493926567f7206da6f82f45ae9",
    }
}


def source_path(task, download=False):
    spec = SOURCES[task]
    path = RAW / spec["file"]
    if not path.exists() and download:
        RAW.mkdir(parents=True, exist_ok=True)
        for url in spec["urls"]:
            try:
                with urlopen(url, timeout=60) as response:
                    data = response.read(8_000_000)
                if sha(data) == spec["sha256"]:
                    path.write_bytes(data)
                    break
                print("Bỏ qua bản không khớp SHA-256", url)
            except OSError as exc:
                print("Lỗi đọc nguồn", exc)
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path.name}. Chạy python -m src.load_data --download")
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Sai SHA-256 của {path.name}. Hãy kiểm tra phiên bản, không ghi đè.")
    return path


def load(task):
    """Không coi dấu ngoặc kép đầu SMS là mở đầu trường CSV nhiều dòng."""
    path = source_path(task)
    if task == "spam":
        with ZipFile(path) as archive:
            lines = archive.read("SMSSpamCollection").decode("utf-8-sig").splitlines()
        for n, line in enumerate(lines, 1):
            label, _, text = line.partition("\t")
            yield {"id": f"sms-{n:05d}", "text": text, "label": label}
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                yield {"id": "olid-" + row["id"], "text": row["tweet"], "label": row["subtask_a"]}


if __name__ == "__main__":
    from collections import Counter
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Tải tệp còn thiếu")
    args = parser.parse_args()
    for task in LABELS:
        source_path(task, args.download)
        print(task, Counter(r["label"] for r in load(task)))
