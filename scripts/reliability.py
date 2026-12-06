"""Summarize raw detection score reliability without fitting a calibrator."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.predictions.open(newline="") as stream:
        for row in csv.DictReader(stream):
            score = float(row["score"])
            match = int(row["matched_box_iou50"])
            if not 0 <= score <= 1 or match not in (0, 1):
                raise ValueError(f"Invalid score or match: {row}")
            groups[row["condition"], row["checkpoint"], min(int(score * 5), 4)].append(
                (score, match)
            )
    if not groups:
        raise ValueError("No prediction records")
    records = []
    for (condition, checkpoint, bin_index), values in sorted(groups.items()):
        scores, matches = zip(*values)
        records.append({
            "condition": condition, "checkpoint": checkpoint, "bin_lower": bin_index / 5,
            "bin_upper": (bin_index + 1) / 5, "count": len(values),
            "mean_score": sum(scores) / len(values), "match_rate": sum(matches) / len(values),
        })
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "reliability.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    checkpoints = ("yolo26n.pt", "yolo26n-seg.pt")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
    for axis, checkpoint in zip(axes, checkpoints, strict=True):
        axis.plot([0, 1], [0, 1], linestyle="--", color="0.6")
        for condition in ("clean", "center_bar"):
            rows = [row for row in records
                    if row["checkpoint"] == checkpoint and row["condition"] == condition]
            if rows:
                axis.scatter([row["mean_score"] for row in rows],
                             [row["match_rate"] for row in rows],
                             s=[20 + 10 * row["count"] ** 0.5 for row in rows], label=condition)
        axis.set(title=checkpoint, xlabel="Mean raw score", xlim=(0, 1), ylim=(0, 1))
        if axis.collections:
            axis.legend()
    axes[0].set_ylabel("Observed match rate at box IoU ≥ 0.50")
    figure.suptitle("Detection score reliability on four pilot images")
    figure.tight_layout()
    figure.savefig(args.output / "reliability.png", dpi=160)


if __name__ == "__main__":
    main()
