"""Giao diện cho TV3. Nạp một lần lúc khởi động, chỉ trả cờ và phiên bản."""
import argparse
import json
from uuid import uuid4
import joblib
from .common import MODELS, TASKS, digest, read_json
from .preprocess import normalize


class ModelUnavailable(RuntimeError):
    """TV3 ánh xạ sang HTTP 503."""


def validate(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise ValueError("Cần 1–500 ký tự sau khi bỏ khoảng trắng hai đầu")
    value = normalize(text.strip())
    if not value:
        raise ValueError("Nội dung rỗng sau chuẩn hóa")
    return value


def load_pair(task, name, base=MODELS):
    if task not in TASKS or name not in ("svm", "rf", "onnx") or (
            name == "onnx" and task != "spam"):
        raise ValueError("Sai cấu hình tác vụ hoặc mô hình")
    try:
        task_spec = read_json(base / "catalog.json")["tasks"][task]
        spec = task_spec["models"]["rf" if name == "onnx" else name]
        tf_file = base / f"{task}_tfidf.joblib"
        if digest(tf_file) != task_spec["tfidf_sha256"]:
            raise ModelUnavailable("Sai bản TF-IDF")
        tf = joblib.load(tf_file)
        if name == "onnx":
            import onnxruntime as ort
            file = base / "spam_rf.onnx"
            meta = read_json(base / "onnx.json")
            if (meta["source_sha256"] != spec["sha256"] or
                    meta["tfidf_sha256"] != task_spec["tfidf_sha256"] or
                    digest(file) != meta["sha256"]):
                raise ModelUnavailable("Sai bản ONNX")
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(file), sess_options=options,
                                           providers=["CPUExecutionProvider"])

            def run(text):
                x = tf.transform([text]).toarray()
                return int(session.run(["label"], {"X": x})[0][0])
            return run, f"onnx-{meta['sha256'][:10]}-{spec['version']}"
        file = base / f"{task}_{name}.joblib"
        if digest(file) != spec["sha256"]:
            raise ModelUnavailable("Sai bản bộ phân loại")
        model = joblib.load(file)
        if model.n_features_in_ != len(tf.vocabulary_) or model.classes_.tolist() != [0, 1]:
            raise ModelUnavailable("Sai chiều hoặc thứ tự lớp")

        def run(text):
            return int(model.predict(tf.transform([text]))[0])
        return run, spec["version"]
    except Exception as exc:
        raise ModelUnavailable(f"Không nạp được {task}/{name}") from exc


class Predictor:
    """Hai mô hình tạm đứng đầu trong nhóm cổ điển. Không thay quyết định C1."""
    def __init__(self, spam=None, offensive=None, base=MODELS):
        try:
            catalog = read_json(base / "catalog.json")
            self.pairs = {}
            for task, name in zip(TASKS, (spam, offensive)):
                key = name or catalog["tasks"][task]["provisional"]
                self.pairs[task] = load_pair(task, key, base)
        except Exception as exc:
            raise ModelUnavailable("Chưa sẵn sàng hai bộ lọc") from exc

    def predict(self, text):
        clean = validate(text)
        result = {"message_id": str(uuid4()), "versions": {}}
        for task, (run, version) in self.pairs.items():
            try:
                result[task] = bool(run(clean))
            except Exception as exc:
                raise ModelUnavailable(f"Lỗi suy luận {task}") from exc
            result["versions"][task] = version
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--spam", choices=["svm", "rf", "onnx"])
    parser.add_argument("--offensive", choices=["svm", "rf"])
    args = parser.parse_args()
    print(json.dumps(Predictor(args.spam, args.offensive).predict(args.text), indent=2))
