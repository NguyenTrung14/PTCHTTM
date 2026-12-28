"""Phân rã điểm quyết định SVM theo đặc trưng trên một dòng xác thực."""
import argparse
import joblib
import numpy as np
from .common import METRICS, MODELS, TASKS, get_split, write_json


def explain(task, sample_id):
    row = next((r for r in get_split(task, "validation") if r["id"] == sample_id), None)
    if row is None:
        raise ValueError("Hãy chọn ID trong tập xác thực của đúng tác vụ")
    tf = joblib.load(MODELS / f"{task}_tfidf.joblib")
    model = joblib.load(MODELS / f"{task}_svm.joblib")
    x = tf.transform([row["text"]])
    terms = tf.get_feature_names_out()
    parts = [dict(term=str(terms[i]), value=float(v), weight=float(model.coef_[0, i]),
                  contribution=float(v * model.coef_[0, i])) for i, v in zip(x.indices, x.data)]
    parts.sort(key=lambda r: -abs(r["contribution"]))
    intercept = float(model.intercept_[0])
    score = float(model.decision_function(x)[0])
    if not np.isclose(intercept + sum(p["contribution"] for p in parts), score):
        raise ValueError("Không khôi phục được điểm")
    return dict(id=sample_id, task=task, split="validation", true=int(row["label"]),
                pred=int(model.predict(x)[0]), intercept=intercept, score=score,
                nonzero=len(parts), top_features=parts[:8])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="spam")
    parser.add_argument("--id", default="sms-00452")
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    if args.examples:
        samples = [("spam", "sms-00452"), ("spam", "sms-00416"),
                   ("offensive", "olid-46028"), ("offensive", "olid-68791")]
        write_json(METRICS / "svm_errors.json", [explain(t, i) for t, i in samples])
    else:
        print(explain(args.task, args.id))
