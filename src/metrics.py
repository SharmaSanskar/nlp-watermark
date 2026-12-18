"""Detection metrics: AUC, TPR at a fixed FPR and a bootstrap CI for AUC.

labels: 1 = watermarked, higher score = more likely watermarked.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(labels, scores):
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def threshold_at_fpr(negative_scores, fpr=0.01):
    return float(np.quantile(np.asarray(negative_scores), 1 - fpr))


def tpr_at_fpr(labels, scores, fpr=0.01, threshold=None):
    # pass a threshold picked on validation. without one it's set on these negatives (val only!)
    labels, scores = np.asarray(labels), np.asarray(scores)
    if threshold is None:
        threshold = threshold_at_fpr(scores[labels == 0], fpr)
    return float((scores[labels == 1] > threshold).mean())


def auc_ci(labels, scores, n=1000, seed=0):
    """95% bootstrap CI for the AUC."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        i = rng.integers(0, len(labels), len(labels))
        if len(set(labels[i].tolist())) == 2:
            values.append(roc_auc_score(labels[i], scores[i]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
