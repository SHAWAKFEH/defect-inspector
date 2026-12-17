import json
from pathlib import Path

import joblib
import torch
from PIL import Image

from defect_inspector.cnn import build_model, defect_probability
from defect_inspector.explain import grad_cam, heatmap_png
from defect_inspector.features import embed, load_feature_extractor

DEFAULT_BUNDLE = Path("models/inspector.joblib")
DEFAULT_CARD = Path("models/model_card.json")


def verdict(probability: float, threshold: float, review_from: float | None = None) -> str:
    """DEFECT at or above the threshold; REVIEW in the borderline band [review_from, threshold); else OK."""
    if probability >= threshold:
        return "DEFECT"
    if review_from is not None and probability >= review_from:
        return "REVIEW"
    return "OK"


class Predictor:
    """Baseline (v1): frozen ResNet-18 features + logistic regression.

    Kept for comparison and as a fallback; the API serves CNNPredictor.
    """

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
        return {
            "label": verdict(defect_probability, self.threshold),
            "defect_probability": round(defect_probability, 4),
            "threshold": self.threshold,
        }


class CNNPredictor:
    """Current model (v2): ResNet-18 fine-tuned end to end, with Grad-CAM."""

    def __init__(
        self, model: torch.nn.Module, threshold: float, version: str = "dev", review_from: float | None = None
    ) -> None:
        self.model = model.eval()
        self.threshold = threshold
        self.version = version
        self.review_from = review_from

    @classmethod
    def from_file(cls, card_path: Path = DEFAULT_CARD) -> "CNNPredictor":
        """Load the weights and threshold named in the model card."""
        card = json.loads(card_path.read_text())
        model = build_model()
        weights = card_path.parent / card["weights"]
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return cls(model, card["threshold"], card.get("version", "cnn"), card.get("review_from"))

    def predict(self, image: Image.Image, explain: bool = False) -> dict:
        if explain:
            probability, cam = grad_cam(self.model, image)
            heatmap = heatmap_png(cam)
        else:
            probability, heatmap = defect_probability(self.model, image), None
        result = {
            "label": verdict(probability, self.threshold, self.review_from),
            "defect_probability": round(probability, 4),
            "threshold": self.threshold,
            "review_from": self.review_from,
            "model_version": self.version,
        }
        if heatmap is not None:
            result["heatmap_png"] = heatmap
        return result
