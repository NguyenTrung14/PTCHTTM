"""SVM tuyến tính cho vector TF-IDF thưa."""
from sklearn.svm import LinearSVC
from .common import SEED


def build():
    return LinearSVC(C=1.0, class_weight="balanced", dual="auto",
                     max_iter=5000, random_state=SEED)
