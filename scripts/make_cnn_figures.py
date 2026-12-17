"""Figures for the README: Grad-CAM examples and the CNN's test confusion matrix.

    python -m scripts.make_cnn_figures
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from defect_inspector.cnn import IMAGE_SIZE, eval_transform
from defect_inspector.data import list_images, split_dataset
from defect_inspector.explain import grad_cam
from defect_inspector.predictor import CNNPredictor
from scripts.finetune import RAW_DIR, CastingDataset, predict_probs

OUT_DIR = Path("docs/images")


def gradcam_grid(predictor: CNNPredictor, test) -> None:
    """Top row: defective parts with the heatmap. Bottom row: the same photos without it."""
    defects = test[test["label"] == "DEFECT"]["path"].head(4)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for col, path in enumerate(defects):
        image = Image.open(path).convert("RGB")
        probability, cam = grad_cam(predictor.model, image)
        shown = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)))
        axes[0, col].imshow(shown)
        axes[0, col].imshow(cam, cmap="inferno", alpha=np.clip(cam, 0, 1) * 0.65)
        axes[0, col].set_title(f"Reject, p = {probability:.3f}", fontsize=11)
        axes[1, col].imshow(shown)
        for row in (0, 1):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel("Grad-CAM", fontsize=13, fontweight="bold")
    axes[1, 0].set_ylabel("Photo", fontsize=13, fontweight="bold")
    fig.suptitle("Where the model looks: defective test-set parts")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gradcam.png", dpi=110)
    plt.close(fig)


def confusion(predictor: CNNPredictor, test) -> None:
    dataset = CastingDataset(test, eval_transform)
    probs = predict_probs(predictor.model, dataset)
    predicted = np.where(probs >= predictor.threshold, "DEFECT", "OK")
    matrix = confusion_matrix(test["label"], predicted, labels=["DEFECT", "OK"])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ConfusionMatrixDisplay(matrix, display_labels=["DEFECT", "OK"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Fine-tuned CNN, test set ({len(test)} images)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_cnn.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictor = CNNPredictor.from_file()
    splits = split_dataset(list_images(RAW_DIR))
    test = splits[splits["split"] == "test"]
    gradcam_grid(predictor, test)
    confusion(predictor, test)
    print(f"Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
