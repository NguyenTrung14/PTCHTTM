"""C6. Chỉ xuất bộ phân loại. Bên gọi vẫn dùng TF-IDF tương ứng trong catalog."""
import joblib
import numpy as np
import onnx
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from .common import MODELS, digest, read_json, write_json

PATH = MODELS / "spam_rf.onnx"


def cpu_session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(PATH), sess_options=options, providers=["CPUExecutionProvider"])


def export():
    spec = read_json(MODELS / "catalog.json")["tasks"]["spam"]
    rf_path = MODELS / "spam_rf.joblib"
    tf_path = MODELS / "spam_tfidf.joblib"
    if digest(rf_path) != spec["models"]["rf"]["sha256"] or digest(tf_path) != spec["tfidf_sha256"]:
        raise ValueError("Sai phiên bản mô hình hoặc TF-IDF")
    rf = joblib.load(rf_path)
    if rf.classes_.tolist() != [0, 1] or rf.n_features_in_ != spec["n_features"]:
        raise ValueError("Sai thứ tự lớp hoặc chiều đầu vào")
    model = convert_sklearn(rf, initial_types=[("X", FloatTensorType([None, rf.n_features_in_]))],
                            options={id(rf): {"zipmap": False}}, target_opset=17)
    onnx.checker.check_model(model)
    PATH.write_bytes(model.SerializeToString())
    session = cpu_session()
    session.run(None, {"X": np.zeros((1, rf.n_features_in_), dtype=np.float32)})
    write_json(MODELS / "onnx.json", dict(sha256=digest(PATH), source_sha256=digest(rf_path),
               tfidf_sha256=digest(tf_path), input="X", dtype="float32", features=rf.n_features_in_,
               classes=[0, 1], outputs=[o.name for o in session.get_outputs()],
               opsets={o.domain or "ai.onnx": o.version for o in model.opset_import},
               providers=session.get_providers()))
    print("ONNX OK", PATH.name, PATH.stat().st_size, "bytes")


if __name__ == "__main__":
    export()
