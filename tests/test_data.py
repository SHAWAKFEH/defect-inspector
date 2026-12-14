from pathlib import Path

import pytest

from defect_inspector.data import list_images, split_dataset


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

def fake_items(n_defect: int = 60, n_ok: int = 40) -> list[tuple[Path, str]]:
    """100 fake (path, label) pairs: 60% DEFECT, like the real dataset."""
    defects = [(Path(f"def_{i}.jpeg"), "DEFECT") for i in range(n_defect)]
    oks = [(Path(f"ok_{i}.jpeg"), "OK") for i in range(n_ok)]
    return defects + oks


def test_split_sizes_are_70_15_15():
    df = split_dataset(fake_items())
    counts = df["split"].value_counts()
    assert counts["train"] == 70
    assert counts["val"] == 15
    assert counts["test"] == 15


def test_no_image_is_in_two_splits():
    df = split_dataset(fake_items())
    train = set(df.loc[df["split"] == "train", "path"])
    val = set(df.loc[df["split"] == "val", "path"])
    test = set(df.loc[df["split"] == "test", "path"])
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert len(train | val | test) == 100


def test_each_split_keeps_the_defect_ratio():
    df = split_dataset(fake_items())
    for split_name in ["train", "val", "test"]:
        part = df[df["split"] == split_name]
        defect_share = (part["label"] == "DEFECT").mean()
        assert defect_share == 0.6


def test_same_seed_gives_same_split():
    first = split_dataset(fake_items(), seed=7)
    second = split_dataset(fake_items(), seed=7)
    assert first.equals(second)        