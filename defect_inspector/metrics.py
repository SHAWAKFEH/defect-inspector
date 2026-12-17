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


def classification_scores(is_defect, probs, threshold: float) -> dict:
    """Recall, precision, false alarms, accuracy and AUC at a given threshold.

    Used by every training script, so all models are compared the same way.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    is_defect = np.asarray(is_defect, dtype=bool)
    pred = np.asarray(probs) >= threshold
    tp = int(np.sum(pred & is_defect))
    fn = int(np.sum(~pred & is_defect))
    fp = int(np.sum(pred & ~is_defect))
    tn = int(np.sum(~pred & ~is_defect))
    return {
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "false_alarms": fp,
        "missed_defects": fn,
        "accuracy": (tp + tn) / len(pred),
        "auc": float(roc_auc_score(is_defect, probs)),
    }

