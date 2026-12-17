from pathlib import Path

import joblib
from PIL import Image

from defect_inspector.features import embed, load_feature_extractor

DEFAULT_BUNDLE = Path("models/inspector.joblib")


class Predictor:
    """Turns one image into a verdict, using the trained classifier and threshold."""

    def __init__(self, classifier, threshold: float) -> None:
        self.extractor = load_feature_extractor()
        self.classifier = classifier
        self.threshold = threshold
        self.defect_column = list(classifier.classes_).index("DEFECT")

    @classmethod
    def from_file(cls, path: Path = DEFAULT_BUNDLE) -> "Predictor":
        """Build a Predictor from the bundle saved by scripts/evaluate.py."""
        bundle = joblib.load(path)
        return cls(bundle["classifier"], bundle["threshold"])

    def predict(self, image: Image.Image) -> dict:
        features = embed(self.extractor, [image])
        probs = self.classifier.predict_proba(features)
        defect_probability = float(probs[0, self.defect_column])
        label = "DEFECT" if defect_probability >= self.threshold else "OK"
        return {
            "label": label,
            "defect_probability": round(defect_probability, 4),
            "threshold": self.threshold,
        }