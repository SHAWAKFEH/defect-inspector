from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from scripts.evaluate import defect_probabilities

OUT_DIR = Path("docs/images")
SPLITS_FILE = Path("data/splits.csv")
FEATURES_FILE = Path("data/features.npz")
BUNDLE_FILE = Path("models/inspector.joblib")


def save_samples(splits: pd.DataFrame) -> None:
    """Grid of 4 good and 4 defective test-set photos."""
    test = splits[splits["split"] == "test"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    for row, label in enumerate(["OK", "DEFECT"]):
        paths = test.loc[test["label"] == label, "path"].head(4)
        for col, path in enumerate(paths):
            ax = axes[row, col]
            ax.imshow(Image.open(path).convert("L"), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(label, fontsize=14, fontweight="bold")
    fig.suptitle("Test-set examples: good parts (top), defective parts (bottom)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.png", dpi=120)
    plt.close(fig)


def save_confusion_matrix() -> None:
    """The final test-set result at the chosen threshold."""
    data = np.load(FEATURES_FILE)
    test = data["splits"] == "test"
    bundle = joblib.load(BUNDLE_FILE)
    clf, threshold = bundle["classifier"], bundle["threshold"]

    probs = defect_probabilities(clf, data["features"][test])
    predictions = np.where(probs >= threshold, "DEFECT", "OK")
    matrix = confusion_matrix(data["labels"][test], predictions, labels=["DEFECT", "OK"])

    fig, ax = plt.subplots(figsize=(5, 4.4))
    ConfusionMatrixDisplay(matrix, display_labels=["DEFECT", "OK"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Test set, 195 images (threshold {threshold:.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_samples(pd.read_csv(SPLITS_FILE))
    save_confusion_matrix()
    print(f"Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()