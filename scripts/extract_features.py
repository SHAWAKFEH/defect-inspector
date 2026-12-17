from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from defect_inspector.features import embed, load_feature_extractor

SPLITS_FILE = Path("data/splits.csv")
OUT_FILE = Path("data/features.npz")
BATCH_SIZE = 32


def main() -> None:
    df = pd.read_csv(SPLITS_FILE)
    model = load_feature_extractor()

    batches = []
    for start in range(0, len(df), BATCH_SIZE):
        paths = df["path"].iloc[start : start + BATCH_SIZE]
        images = [Image.open(path) for path in paths]
        batches.append(embed(model, images))
        print(f"{min(start + BATCH_SIZE, len(df))}/{len(df)} images")

    features = np.concatenate(batches)
    np.savez(
        OUT_FILE,
        features=features,
        labels=df["label"].to_numpy(dtype=str),
        splits=df["split"].to_numpy(dtype=str),
    )
    print(f"Saved features with shape {features.shape} to {OUT_FILE}")


if __name__ == "__main__":
    main()