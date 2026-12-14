from pathlib import Path

from defect_inspector.data import list_images, split_dataset

RAW_DIR = Path("data/raw/casting_512x512/casting_512x512")
OUT_FILE = Path("data/splits.csv")


def main() -> None:
    items = list_images(RAW_DIR)
    df = split_dataset(items)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(df)} rows to {OUT_FILE}")
    print(df.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()