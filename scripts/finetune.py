"""Fine-tune ResNet-18 end to end and track every run with MLflow.

Run from the project root:
    python -m scripts.finetune --epochs 8 --lr 3e-4
    mlflow ui            # then open http://127.0.0.1:5000 to compare runs

The threshold is chosen on the validation set (recall >= 99%, like the baseline).
The test set is only scored for the record; model selection uses validation.
"""

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from defect_inspector.cnn import IMAGE_SIZE, build_model, eval_transform, train_transform
from defect_inspector.data import list_images, split_dataset
from defect_inspector.metrics import choose_threshold, classification_scores as scores

RAW_DIR = Path("data/raw/casting_512x512/casting_512x512")
IMAGENET_WEIGHTS = Path("models/resnet18-imagenet.pth")
OUT_DIR = Path("models")
MIN_RECALL = 0.99


class CastingDataset(torch.utils.data.Dataset):
    """Images are decoded once and kept in memory; the transform runs every epoch."""

    def __init__(self, frame: pd.DataFrame, transform) -> None:
        # Resize once with the same operation serving uses, so train and serve match.
        resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        self.images = [resize(Image.open(p).convert("RGB")) for p in frame["path"]]
        self.targets = torch.tensor((frame["label"] == "DEFECT").to_numpy(), dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        return self.transform(self.images[i]), self.targets[i]


@torch.no_grad()
def predict_probs(model: torch.nn.Module, dataset: CastingDataset) -> np.ndarray:
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=64)
    return np.concatenate([torch.sigmoid(model(x)).squeeze(1).numpy() for x, _ in loader])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--arch", choices=["resnet18", "deit_tiny"], default="resnet18")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    splits = split_dataset(list_images(RAW_DIR))
    train = CastingDataset(splits[splits["split"] == "train"], train_transform)
    val = CastingDataset(splits[splits["split"] == "val"], eval_transform)
    test = CastingDataset(splits[splits["split"] == "test"], eval_transform)

    weights = str(IMAGENET_WEIGHTS) if args.arch == "resnet18" else "imagenet"
    model = build_model(weights, arch=args.arch)
    if args.freeze_backbone:
        head = "fc." if args.arch == "resnet18" else "head."
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(head)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True)

    mlflow.set_experiment("defect-inspector")
    with mlflow.start_run(run_name=f"{args.arch}-{'frozen' if args.freeze_backbone else 'finetune'}"):
        n_params = sum(p.numel() for p in model.parameters())
        mlflow.log_params(vars(args) | {"model": args.arch, "parameters": n_params, "image_size": 224, "min_recall": MIN_RECALL})
        start = time.time()

        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for x, y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x).squeeze(1), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
            scheduler.step()

            val_probs = predict_probs(model, val)
            val_loss = torch.nn.functional.binary_cross_entropy(
                torch.tensor(val_probs).clamp(1e-6, 1 - 1e-6), val.targets
            ).item()
            val_auc = roc_auc_score(val.targets.numpy(), val_probs)
            mlflow.log_metrics(
                {"train_loss": total / len(train), "val_loss": val_loss, "val_auc": val_auc}, step=epoch
            )
            print(f"epoch {epoch}: train_loss {total / len(train):.4f}  val_loss {val_loss:.4f}  val_auc {val_auc:.4f}")

        val_defect = val.targets.numpy().astype(bool)
        val_probs = predict_probs(model, val)
        threshold = float(choose_threshold(list(val_defect), list(val_probs), MIN_RECALL))
        val_scores = scores(val_defect, val_probs, threshold)
        test_scores = scores(test.targets.numpy().astype(bool), predict_probs(model, test), threshold)

        mlflow.log_metric("threshold", threshold)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_scores.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_metric("train_minutes", (time.time() - start) / 60)

        run_id = mlflow.active_run().info.run_id
        prefix = "cnn" if args.arch == "resnet18" else args.arch
        weights_file = OUT_DIR / f"{prefix}-{run_id[:8]}.pt"
        torch.save(model.state_dict(), weights_file)
        card = {
            "run_id": run_id,
            "weights": weights_file.name,
            "arch": args.arch,
            "threshold": threshold,
            "params": vars(args),
            "validation": val_scores,
            "test": test_scores,
        }
        card_file = OUT_DIR / f"{prefix}-{run_id[:8]}.json"
        card_file.write_text(json.dumps(card, indent=2, default=float))
        mlflow.log_artifact(str(card_file))

        print(f"\nthreshold {threshold:.4f}")
        print("validation:", {k: round(float(v), 4) for k, v in val_scores.items()})
        print("test:      ", {k: round(float(v), 4) for k, v in test_scores.items()})
        print(f"saved {weights_file} and {card_file}")


if __name__ == "__main__":
    main()
