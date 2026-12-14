from pathlib import Path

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