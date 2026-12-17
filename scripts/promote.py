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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="file stem written by finetune, e.g. cnn-baebf3df")
    parser.add_argument("--min-recall", type=float, default=1.0)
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

    shutil.copy(MODELS / card["weights"], MODELS / "defect_cnn.pt")
    production = {
        "version": f"cnn-{card['run_id'][:8]}",
        "weights": "defect_cnn.pt",
        "threshold": threshold,
        "min_recall": args.min_recall,
        "mlflow_run_id": card["run_id"],
        "training": card["params"],
        "validation": val_scores,
        "test": test_scores,
    }
    (MODELS / "model_card.json").write_text(json.dumps(production, indent=2, default=float))

    mlflow.set_experiment("defect-inspector")
    client = mlflow.MlflowClient()
    client.set_tag(card["run_id"], "stage", "production")
    client.log_metric(card["run_id"], "production_threshold", threshold)

    print(f"promoted {production['version']} with threshold {threshold:.4f}")
    print("validation:", {k: round(float(v), 4) for k, v in val_scores.items()})
    print("test:      ", {k: round(float(v), 4) for k, v in test_scores.items()})


if __name__ == "__main__":
    main()
