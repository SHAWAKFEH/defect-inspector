def defect_rate(labels: list[str]) -> float:
    """Return the share of parts labeled "DEFECT".

    An empty list returns 0.0: no parts inspected means no defects found.
    """
    if not labels:
        return 0.0
    defects = sum(1 for label in labels if label == "DEFECT")
    return defects / len(labels)