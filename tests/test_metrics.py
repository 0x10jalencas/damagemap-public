import numpy as np
from damagemap_review.metrics import error_capture


def test_perfect_ranking_captures_all_errors_within_budget():
    scores = np.array([0.9, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    err = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert error_capture(scores, err, 0.2) == 1.0
