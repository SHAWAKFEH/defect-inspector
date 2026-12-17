import pytest

from defect_inspector.metrics import choose_threshold, defect_rate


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

# 3 real defects (probs 0.9, 0.7, 0.4) and 2 good parts (probs 0.6, 0.1)
IS_DEFECT = [True, True, True, False, False]
PROBS = [0.9, 0.7, 0.4, 0.6, 0.1]


def test_full_recall_needs_lowest_defect_prob():
    assert choose_threshold(IS_DEFECT, PROBS, min_recall=1.0) == 0.4


def test_lower_recall_target_allows_higher_threshold():
    assert choose_threshold(IS_DEFECT, PROBS, min_recall=0.6) == 0.7


def test_no_real_defects_raises():
    with pytest.raises(ValueError):
        choose_threshold([False, False], [0.3, 0.8], min_recall=0.9)    