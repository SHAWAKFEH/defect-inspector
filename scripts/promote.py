"""Promote one trained run to production.

    python -m scripts.promote cnn-baebf3df --min-recall 1.0

Steps:
1. Load the run's weights and re-score the validation set.
2. Choose the serving threshold on validation (highest threshold reaching min-recall).
3. Score the test set once at that threshold, for the record.
4. Write models/defect_cnn.pt + models/model_card.json (what the API loads)
   and tag the MLflow run as "production".
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mlflow

from defect_inspector.cnn import build_model, eval_transform
from defect_inspector.data import list_images, split_dataset
from defect_inspector.metrics import choose_threshold, classification_scores
from scripts.finetune import RAW_DIR, CastingDataset, predict_probs

import torch

MODELS = Path("models")
REGISTERED_NAME = "defect-inspector"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="file stem written by finetune, e.g. cnn-baebf3df")
    parser.add_argument("--min-recall", type=float, default=1.0)
    parser.add_argument("--review-from", type=float, default=0.2,
                        help="probabilities from here up to the threshold go to manual review")
    args = parser.parse_args()

    card = json.loads((MODELS / f"{args.run}.json").read_text())
    model = build_model()
    model.load_state_dict(torch.load(MODELS / card["weights"], map_location="cpu", weights_only=True))

    splits = split_dataset(list_images(RAW_DIR))
    val = CastingDataset(splits[splits["split"] == "val"], eval_transform)
    test = CastingDataset(splits[splits["split"] == "test"], eval_transform)

    val_probs = predict_probs(model, val)
    val_defect = val.targets.numpy().astype(bool)
    threshold = float(choose_threshold(list(val_defect), list(val_probs), args.min_recall))
    val_scores = classification_scores(val_defect, val_probs, threshold)
    test_scores = classification_scores(test.targets.numpy().astype(bool), predict_probs(model, test), threshold)

    def in_review(probs):
        return int(((probs >= args.review_from) & (probs < threshold)).sum())

    test_probs = predict_probs(model, test)
    val_scores["sent_to_review"] = in_review(val_probs)
    test_scores["sent_to_review"] = in_review(test_probs)

    # Drift reference for monitoring: what "normal" input looks like in training.
    from PIL import Image, ImageStat
    import statistics

    brightness = [ImageStat.Stat(Image.open(p).convert("L")).mean[0] for p in splits[splits["split"] == "train"]["path"]]
    reference = {
        "brightness_mean": round(statistics.fmean(brightness), 1),
        "brightness_std": round(statistics.pstdev(brightness), 1),
        "review_rate": round((val_scores["sent_to_review"] + test_scores["sent_to_review"]) / (len(val) + len(test)), 3),
    }

    shutil.copy(MODELS / card["weights"], MODELS / "defect_cnn.pt")
    version = f"cnn-{card['run_id'][:8]}"
    sha256 = hashlib.sha256((MODELS / "defect_cnn.pt").read_bytes()).hexdigest()
    production = {
        "version": version,
        "weights": "defect_cnn.pt",
        "weights_sha256": sha256,
        # Deployment artifact: the weights live in a GitHub Release, not in Git.
        "weights_url": f"https://github.com/SHAWAKFEH/defect-inspector/releases/download/model-{version}/defect_cnn.pt",
        "threshold": threshold,
        "min_recall": args.min_recall,
        "review_from": args.review_from,
        "mlflow_run_id": card["run_id"],
        "training": card["params"],
        "validation": val_scores,
        "test": test_scores,
        "reference": reference,
    }
    (MODELS / "model_card.json").write_text(json.dumps(production, indent=2, default=float))

    # Model registry: store the model as a new registered version and point the
    # "production" alias at it. Rolling back = moving the alias to an older version.
    mlflow.set_experiment("defect-inspector")
    client = mlflow.MlflowClient()
    with mlflow.start_run(run_id=card["run_id"]):
        mlflow.log_metric("production_threshold", threshold)
        example = torch.zeros(1, 3, 224, 224)
        info = mlflow.pytorch.log_model(
            model, name="model", registered_model_name=REGISTERED_NAME, input_example=example.numpy()
        )
    model_version = info.registered_model_version
    client.set_registered_model_alias(REGISTERED_NAME, "production", model_version)
    client.set_model_version_tag(REGISTERED_NAME, model_version, "threshold", f"{threshold:.4f}")
    client.set_model_version_tag(REGISTERED_NAME, model_version, "weights_sha256", sha256)
    production["registry"] = {"name": REGISTERED_NAME, "version": int(model_version), "alias": "production"}
    (MODELS / "model_card.json").write_text(json.dumps(production, indent=2, default=float))

    print(f"promoted {version} (registry version {model_version}, alias production), threshold {threshold:.4f}")
    print(f"weights sha256: {sha256}")
    print("validation:", {k: round(float(v), 4) for k, v in val_scores.items()})
    print("test:      ", {k: round(float(v), 4) for k, v in test_scores.items()})


if __name__ == "__main__":
    main()
