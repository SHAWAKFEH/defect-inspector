from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASS_FOLDERS = {"def_front": "DEFECT", "ok_front": "OK"}
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def list_images(root: Path) -> list[tuple[Path, str]]:
    """Return (image path, label) pairs for every image under root.

    Expects one sub-folder per class: def_front -> DEFECT, ok_front -> OK.
    Paths are sorted, so the result is identical on every run.
    """
    items = []
    for folder, label in CLASS_FOLDERS.items():
        class_dir = root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                items.append((path, label))
    return items
def split_dataset(
    items: list[tuple[Path, str]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign every item to train, val or test, stratified by label.

    Returns a table with columns: path, label, split.
    The same items and seed always give the same split.
    """
    df = pd.DataFrame(items, columns=["path", "label"])
    df["path"] = df["path"].astype(str)

    train_df, rest_df = train_test_split(
        df,
        test_size=val_size + test_size,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        rest_df,
        test_size=test_size / (val_size + test_size),
        stratify=rest_df["label"],
        random_state=seed,
    )

    return pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )