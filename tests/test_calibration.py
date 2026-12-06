import numpy as np
import torch

from scripts.calibrate import evaluate, fit_temperature, score_logits


def test_temperature_reduces_overconfidence_on_separate_fixture():
    temperature = fit_temperature(np.array([0.99, 0.98, 0.97, 0.96]), np.array([1, 0, 1, 0]))
    scores = np.array([0.95, 0.94, 0.93, 0.92])
    matches = np.array([1, 0, 1, 0])
    adjusted = torch.sigmoid(score_logits(scores) / temperature).numpy()
    assert temperature > 1
    assert np.array_equal(np.argsort(scores), np.argsort(adjusted))
    assert evaluate(adjusted, matches)["log_loss"] < evaluate(scores, matches)["log_loss"]
