"""Giới hạn cây và độ sâu cho máy cá nhân. Đo suy luận trên một luồng."""
from sklearn.ensemble import RandomForestClassifier
from .common import SEED


def build():
    return RandomForestClassifier(n_estimators=120, max_depth=80, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=4,
                                  random_state=SEED)
