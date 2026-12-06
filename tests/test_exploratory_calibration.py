import numpy as np
import pytest

from scripts.exploratory_calibration import expit, fit, logit, threshold


def test_threshold_respects_equal_score_groups_and_precision():
    scores = np.array([.9, .8, .8, .2])
    assert threshold(scores, np.array([True, False, False, True])) == pytest.approx(.2)
    assert threshold(scores[:3], np.array([True, False, False])) == pytest.approx(.9)
    assert threshold(scores[:3], np.zeros(3, dtype=bool)) is None


def test_global_fit_improves_brier_on_fixture_without_reordering():
    scores = np.repeat([.05, .2, .4], 4)
    truth = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0])
    slope, intercept = fit(scores, truth, np.repeat("small", len(scores)), False)
    calibrated = expit(logit(scores) * slope + intercept)
    assert slope > 0
    assert np.mean((calibrated - truth) ** 2) < np.mean((scores - truth) ** 2)
