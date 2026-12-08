import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score, precision_recall_curve, precision_score, recall_score)

def select_threshold(y_true, scores, min_precision=0.10):
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)

    if y_true.ndim != 1 or scores.ndim != 1 or y_true.size != scores.size:
        raise ValueError("y_true and scores must be one-dimensional arrays of equal size.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must contain only finite values.")
    if not 0 <= min_precision <= 1:
        raise ValueError("min_precision must be between 0 and 1.")
    if np.unique(y_true).size != 2:
        raise ValueError("Threshold selection requires both classes in validation data.")

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    eligible = np.flatnonzero(precision >= min_precision)

    if eligible.size == 0:
        raise ValueError(
            f"No validation threshold meets the minimum precision of {min_precision:.2f}."
        )

    f2 = 5 * precision * recall / (4 * precision + recall + 1e-12)
    best_index = max(
        eligible,
        key=lambda index: (f2[index], recall[index], precision[index]),
    )

    return float(thresholds[best_index])


def evaluate_binary(y_true, scores, threshold):
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)

    if y_true.ndim != 1 or scores.ndim != 1 or y_true.size != scores.size:
        raise ValueError("y_true and scores must be one-dimensional arrays of equal size.")
    
    if not np.isfinite(scores).all():
        raise ValueError("Scores must contain only finite values.")

    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "average_precision": average_precision_score(y_true, scores),
        "accuracy": accuracy_score(y_true, y_pred),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }