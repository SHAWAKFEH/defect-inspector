import numpy as np
import pytest
from PIL import Image

from defect_inspector.predictor import Predictor


class FakeClassifier:
    """Behaves like a trained classifier, but returns a fixed DEFECT probability."""

    classes_ = np.array(["DEFECT", "OK"])

    def __init__(self, defect_probability: float) -> None:
        self.defect_probability = defect_probability

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.defect_probability
        return np.array([[p, 1 - p]] * len(X))


@pytest.mark.parametrize(
    ("defect_probability", "threshold", "expected_label"),
    [
        (0.80, 0.50, "DEFECT"),
        (0.30, 0.50, "OK"),
        (0.30, 0.25, "DEFECT"),
        (0.25, 0.25, "DEFECT"),
    ],
    ids=["above", "below", "low_threshold_catches_more", "exactly_at_threshold"],
)
def test_threshold_decides_the_label(defect_probability, threshold, expected_label):
    predictor = Predictor(FakeClassifier(defect_probability), threshold)
    result = predictor.predict(Image.new("L", (300, 300)))
    assert result["label"] == expected_label
    assert result["defect_probability"] == defect_probability
    assert result["threshold"] == threshold


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.95, "DEFECT"), (0.77, "DEFECT"), (0.5, "REVIEW"), (0.2, "REVIEW"), (0.19, "OK"), (0.0, "OK")],
)
def test_review_band_between_review_from_and_threshold(probability, expected):
    from defect_inspector.predictor import verdict

    assert verdict(probability, threshold=0.77, review_from=0.2) == expected


def test_no_review_band_when_not_configured():
    from defect_inspector.predictor import verdict

    assert verdict(0.5, threshold=0.77) == "OK"

