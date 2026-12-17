from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES_FILE = Path("data/features.npz")
MODEL_FILE = Path("models/classifier.joblib")


def main() -> None:
    data = np.load(FEATURES_FILE)
    X, y, splits = data["features"], data["labels"], data["splits"]

    train = splits == "train"
    val = splits == "val"

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(X[train], y[train])

    predictions = clf.predict(X[val])
    print("Confusion matrix (rows = actual, columns = predicted: DEFECT, OK)")
    print(confusion_matrix(y[val], predictions, labels=["DEFECT", "OK"]))
    print(classification_report(y[val], predictions, digits=3))

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(clf, MODEL_FILE)
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()