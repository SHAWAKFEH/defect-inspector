"""Score the v1 baseline (frozen ResNet-18 + logistic regression) the same way as the CNN
and log it to MLflow, so both models sit side by side in the MLflow UI.

    python -m scripts.log_baseline
"""

from pathlib import Path

import joblib
import mlflow
import numpy as np

from defect_inspector.data import list_images, split_dataset
from defect_inspector.features import embed, load_feature_extractor
from defect_inspector.metrics import classification_scores
from PIL import Image

RAW_DIR = Path("data/raw/casting_512x512/casting_512x512")
BUNDLE = Path("models/inspector.joblib")


def main() -> None:
    splits = split_dataset(list_images(RAW_DIR))
    bundle = joblib.load(BUNDLE)
    clf, threshold = bundle["classifier"], bundle["threshold"]
    defect_col = list(clf.classes_).index("DEFECT")
    extractor = load_feature_extractor()

    mlflow.set_experiment("defect-inspector")
    with mlflow.start_run(run_name="baseline-frozen-logreg"):
        mlflow.log_params({"model": "resnet18-frozen + logistic regression", "threshold_source": "validation"})
        mlflow.log_metric("threshold", threshold)
        for name in ["val", "test"]:
            part = splits[splits["split"] == name]
            features = np.concatenate([
                embed(extractor, [Image.open(p) for p in part["path"][i:i + 32]])
                for i in range(0, len(part), 32)
            ])
            probs = clf.predict_proba(features)[:, defect_col]
            result = classification_scores(part["label"] == "DEFECT", probs, threshold)
            mlflow.log_metrics({f"{name}_{k}": v for k, v in result.items()})
            print(name, {k: round(float(v), 4) for k, v in result.items()})


if __name__ == "__main__":
    main()
