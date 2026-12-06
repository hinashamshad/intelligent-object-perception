"""Audit saved scale-aware confidence without fitting or choosing a threshold."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from scripts.analyze_targeted_crops import RULES
from scripts.four_seed_scale import PILOT, ROOT, SEEDS, SIZES
from scripts.tiled_comparison import read, sha


def reliability(scores, correct):
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if not len(scores):
        return {"brier": None, "ece": None, "bins": []}
    indices = np.minimum((scores * 10).astype(int), 9)
    bins = []
    for index in range(10):
        selected = indices == index
        count = int(selected.sum())
        if count:
            bins.append({"bin": index, "count": count, "mean_score": float(scores[selected].mean()),
                         "precision": float(correct[selected].mean())})
    return {"brier": float(np.mean((scores - correct) ** 2)),
            "ece": sum(b["count"] * abs(b["mean_score"] - b["precision"]) for b in bins) / len(scores),
            "bins": bins}


def validate_membership(records, manifest):
    names = [row["image"] for row in records]
    expected = {Path(row["image"]).name for row in manifest}
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError("Prediction image membership differs from manifest")


def summarize(evaluation, size):
    manifest = read(evaluation / "manifest.json")
    records = [json.loads(line) for line in (evaluation / f"train{size}/predictions.jsonl").read_text().splitlines()]
    validate_membership(records, manifest)
    counts, bins = Counter(), Counter()
    targets = 0
    all_scores, correct = [], []
    for row in records:
        shape = row["height_width"]
        gt = RULES.targets(evaluation / "inputs/labels/val" / Path(row["image"]).with_suffix(".txt").name, shape)
        boxes, scores, decisions = RULES.classify(row, gt)
        targets += len(gt)
        target_sizes = RULES.sizes(gt, shape)
        predicted_sizes = RULES.sizes(boxes, shape)
        for score, (target, duplicate), predicted_size in zip(scores, decisions, predicted_sizes, strict=True):
            group = predicted_size if target is None else target_sizes[target]
            label = "duplicate" if duplicate else "fp" if target is None else "tp"
            is_correct = target is not None
            all_scores.append(float(score))
            correct.append(is_correct)
            counts[f"overall_{label}"] += 1
            if score >= .25:
                counts[f"overall_{label}_025"] += 1
            if group == "small":
                counts[f"small_{label}"] += 1
                if score >= .25:
                    counts[f"small_{label}_025"] += 1
                index = np.searchsorted([.002, .005, .01, .05, .10, .25], score, side="right")
                bins[f"{label}_{index}"] += 1
    with (evaluation / "analysis/per_target.csv").open(newline="") as stream:
        small = [row for row in csv.DictReader(stream) if row["train_size"] == str(size) and row["size"] == "small"]
    localized = [float(row["best_score_at_iou50"]) for row in small if float(row["best_raw_iou"]) >= .50]
    endpoints = {}
    for suffix, name in (("", "export_floor"), ("_025", "confidence_025")):
        tp = counts[f"overall_tp{suffix}"]
        fp = counts[f"overall_fp{suffix}"] + counts[f"overall_duplicate{suffix}"]
        endpoints[name] = {"predictions": tp + fp, "tp": tp, "fp": fp, "fn": targets - tp}
    return {"images": len(records), "targets": targets, "endpoints": endpoints,
            "reliability_at_export_floor": reliability(all_scores, correct),
            "median_tp_score": median([score for score, hit in zip(all_scores, correct, strict=True) if hit]) if any(correct) else None,
            "median_fp_score": median([score for score, hit in zip(all_scores, correct, strict=True) if not hit]) if not all(correct) else None,
            "median_forward_ms": median(row["forward_ms"] for row in records),
            "small_targets": len(small), "raw_localized": len(localized),
            "raw_localized_below_025": sum(score < .25 for score in localized),
            "raw_median_localized_confidence": median(localized) if localized else None,
            "postprocessed_counts": dict(counts), "postprocessed_score_bins": dict(bins)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = sha(PILOT / "evaluation/manifest.json")
    rows = []
    for seed in SEEDS:
        run = PILOT if seed == 0 else ROOT / f"seed_{seed}"
        evaluation = run / "evaluation"
        if sha(evaluation / "manifest.json") != expected:
            raise ValueError(f"Seed {seed} manifest changed")
        for size in SIZES:
            record = read(run / f"train{size}/checkpoints.json")["12"]
            if sha(run / f"train{size}" / record["path"]) != record["sha256"]:
                raise ValueError(f"Seed {seed}, {size}px checkpoint changed")
            rows.append({"seed": seed, "train_size": size, "checkpoint_sha256": record["sha256"],
                         **summarize(evaluation, size)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"code_sha256": sha(Path(__file__)), "manifest_sha256": expected, "inference_size": 320,
                   "threshold": .25, "match_iou": .50, "score_bin_edges": [.002, .005, .01, .05, .10, .25],
                   "official_test_used": False, "calibration_fitted": False, "rows": rows}, stream, indent=2)


if __name__ == "__main__":
    main()
