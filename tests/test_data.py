from pathlib import Path

import pytest

from defect_inspector.data import list_images


def make_dataset(root: Path, n_defect: int, n_ok: int) -> None:
    """Create empty fake image files in the expected folder layout."""
    (root / "def_front").mkdir()
    (root / "ok_front").mkdir()
    for i in range(n_defect):
        (root / "def_front" / f"def_{i}.jpeg").touch()
    for i in range(n_ok):
        (root / "ok_front" / f"ok_{i}.jpeg").touch()


def test_labels_come_from_folder_names(tmp_path):
    make_dataset(tmp_path, n_defect=3, n_ok=2)
    labels = [label for _, label in list_images(tmp_path)]
    assert labels.count("DEFECT") == 3
    assert labels.count("OK") == 2


def test_non_image_files_are_ignored(tmp_path):
    make_dataset(tmp_path, n_defect=1, n_ok=1)
    (tmp_path / "ok_front" / "notes.txt").touch()
    assert len(list_images(tmp_path)) == 2


def test_missing_class_folder_raises(tmp_path):
    (tmp_path / "def_front").mkdir()
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path)