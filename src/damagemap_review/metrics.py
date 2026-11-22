"""Evaluation: how many of DamageMap's wrong predictions does a review ranking surface?"""
import numpy as np
from sklearn.metrics import roc_auc_score


def error_capture(scores: np.ndarray, is_error: np.ndarray, budget: float) -> float:
    """Fraction of all errors found by reviewing the top `budget` fraction by score."""
    n = len(scores)
    k = max(1, int(round(budget * n)))
    top = np.argsort(-scores, kind="stable")[:k]
    return float(is_error[top].sum() / max(1, is_error.sum()))


def error_auroc(scores: np.ndarray, is_error: np.ndarray) -> float:
    return float(roc_auc_score(is_error, scores))


def random_capture(budget: float) -> float:
    """Expected capture of a random ranking (== budget)."""
    return budget
