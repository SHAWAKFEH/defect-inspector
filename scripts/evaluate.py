from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from defect_inspector.metrics import choose_threshold

FEATURES_FILE = Path("data/features.npz")
MODEL_FILE = Path("models/classifier.joblib")
BUNDLE_FILE = Path("models/inspector.joblib")
MIN_RECALL = 0.99


def defect_probabilities(clf, X: np.ndarray) -> np.ndarray:
    """Probability of DEFECT for each row of X."""
    defect_column = list(clf.classes_).index("DEFECT")
    return clf.predict_proba(X)[:, defect_column]


def report(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float) -> None:
    predictions = np.where(probs >= threshold, "DEFECT", "OK")
    print(f"\n=== {name} (threshold {threshold:.3f}) ===")
    print("Confusion matrix (rows = actual, columns = predicted: DEFECT, OK)")
    print(confusion_matrix(y_true, predictions, labels=["DEFECT", "OK"]))
    print(classification_report(y_true, predictions, digits=3))


def main() -> None:
    data = np.load(FEATURES_FILE)
    X, y, splits = data["features"], data["labels"], data["splits"]
    val = splits == "val"
    test = splits == "test"

    clf = joblib.load(MODEL_FILE)

    val_probs = defect_probabilities(clf, X[val])
    threshold = choose_threshold(
        list(y[val] == "DEFECT"), list(val_probs), MIN_RECALL
    )
    report("Validation", y[val], val_probs, threshold)

    test_probs = defect_probabilities(clf, X[test])
    report("TEST (final, run once)", y[test], test_probs, threshold)

    joblib.dump({"classifier": clf, "threshold": float(threshold)}, BUNDLE_FILE)
    print(f"Saved classifier and threshold to {BUNDLE_FILE}")


if __name__ == "__main__":
    main()