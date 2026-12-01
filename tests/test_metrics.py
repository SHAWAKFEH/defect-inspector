import pytest

from defect_inspector.metrics import defect_rate


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["OK", "DEFECT", "OK", "OK"], 0.25),
        (["DEFECT", "DEFECT"], 1.0),
        (["OK", "OK", "OK"], 0.0),
        (["DEFECT", "OK"], 0.5),
        (["defect", "OK"], 0.0),
    ],
    ids=["mixed", "all_defects", "no_defects", "half", "lowercase_not_counted"],
)
def test_defect_rate(labels, expected):
    assert defect_rate(labels) == expected


def test_empty_list_returns_zero():
    assert defect_rate([]) == 0.0