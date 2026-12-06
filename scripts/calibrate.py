"""Fit score calibration on one image split and evaluate on another."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def read_predictions(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"image_id", "score", "matched_box_iou50", "checkpoint"} <= rows[0].keys():
        raise ValueError("Expected image_id, checkpoint, score and matched_box_iou50 columns")
    ids = {row["image_id"].strip() for row in rows}
    models = {row["checkpoint"] for row in rows}
    scores = np.array([float(row["score"]) for row in rows])
    matches = np.array([int(row["matched_box_iou50"]) for row in rows])
    if (
        "" in ids or len(models) != 1 or "" in models
        or not np.all((scores >= 0) & (scores <= 1))
        or not np.all(np.isin(matches, [0, 1]))
    ):
        raise ValueError("Supply valid scores and matches for one checkpoint with stable image IDs")
    return ids, models, scores, matches


def score_logits(scores):
    return torch.logit(torch.as_tensor(scores, dtype=torch.float64), eps=1e-6)


def fit_temperature(scores, matches):
    logits = score_logits(scores).numpy()
    # Search temperatures without changing prediction ranking.
    temperatures = np.geomspace(0.1, 10, 201)
    signed_logits = (1 - 2 * matches) * logits
    return float(min(temperatures, key=lambda value: np.logaddexp(0, signed_logits / value).mean()))


def evaluate(scores, matches):
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return {
        "brier": float(np.mean((scores - matches) ** 2)),
        "log_loss": float(-np.mean(matches * np.log(clipped)
                                   + (1 - matches) * np.log1p(-clipped))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cal_ids, cal_models, scores, matches = read_predictions(args.calibration)
    test_ids, test_models, test_scores, test_matches = read_predictions(args.test)
    if cal_ids & test_ids or cal_models != test_models:
        parser.error("Use disjoint image IDs and the same checkpoint in both splits")
    if len(set(matches)) != 2:
        parser.error("Calibration requires both matched and unmatched predictions")
    temperature = fit_temperature(scores, matches)
    adjusted = torch.sigmoid(score_logits(test_scores) / temperature).numpy()
    report = {
        "checkpoint": next(iter(cal_models)),
        "temperature": temperature,
        "calibration_images_with_predictions": len(cal_ids),
        "test_images_with_predictions": len(test_ids),
        "calibration_predictions": len(scores),
        "test_predictions": len(test_scores),
        "raw_test": evaluate(test_scores, test_matches),
        "calibrated_test": evaluate(adjusted, test_matches),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
