def defect_rate(labels: list[str]) -> float:
    """Return the share of parts labeled "DEFECT".

    An empty list returns 0.0: no parts inspected means no defects found.
    """
    if not labels:
        return 0.0
    defects = sum(1 for label in labels if label == "DEFECT")
    return defects / len(labels)

def choose_threshold(
    is_defect: list[bool], defect_probs: list[float], min_recall: float
) -> float:
    """Return the highest threshold that still catches min_recall of the defects.

    A part is flagged DEFECT when its defect probability is >= the threshold.
    The highest such threshold gives the fewest false alarms.
    """
    total_defects = sum(is_defect)
    if total_defects == 0:
        raise ValueError("Need at least one real defect to measure recall")

    for threshold in sorted(set(defect_probs), reverse=True):
        caught = sum(
            1
            for defect, prob in zip(is_defect, defect_probs)
            if defect and prob >= threshold
        )
        if caught / total_defects >= min_recall:
            return threshold
    return 0.0