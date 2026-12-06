"""Summarize locked exploratory outcomes without selecting an arm or threshold."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.tiled_comparison import read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    metadata = read(run / "run_metadata.json")
    if sha(run / "manifest.json") != metadata["manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    rows = {tag: read(run / tag / "calibration.json") for tag in metadata["seed_checkpoints"]}
    lines = ["# Exploratory calibration results", "",
             "Session independence is unknown. The evaluation uses 128 locked development images. "
             "No official test images were used.", "",
             "| Checkpoint | Method | Brier | ECE | Precision | Recall | Small TP | Small recall | Threshold |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def fmt(value):
        return "—" if value is None else f"{value:.5f}"

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True, layout="constrained")
    for axis, (tag, result) in zip(axes.flat, rows.items(), strict=True):
        axis.plot([0, 1], [0, 1], ":", color="grey")
        axis.set(title=tag, xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed TP fraction")
        for name, data in result["methods"].items():
            r = data["reliability"]
            axis.plot([b["mean_score"] for b in r["bins"]], [b["precision"] for b in r["bins"]],
                      marker="o", markersize=3, label=name.replace("_", " "))
            values = [r["brier"], r["ece"], data["precision"], data["recall"],
                      data["small_tp"], data["small_recall"], data["threshold"]]
            lines.append(f"| {tag} | {name} | " + " | ".join(map(fmt, values)) + " |")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Locked developmental reliability by checkpoint")
    lines.extend(["", "| Training size | Method | Mean paired Brier change | Paired SD |",
                  "|---|---|---:|---:|"])
    for size in (320, 480):
        for method in ("global", "size_conditioned"):
            deltas = []
            for seed in range(4):
                result = rows[f"s{seed}_{size}"]["methods"]
                deltas.append(result[method]["reliability"]["brier"] - result["raw"]["reliability"]["brier"])
            lines.append(f"| {size} | {method} | {mean(deltas):+.6f} | {stdev(deltas):.6f} |")
    lines.extend(["", "Thresholds were selected on the threshold partition. The locked partition may achieve "
                  "less than 50% precision. Size-conditioned reranking can change one-to-one assignments, "
                  "so reliability describes each method's operational ranking. The four seeds share the same images.", ""])
    with (run / "results.md").open("x", encoding="utf-8") as output:
        output.write("\n".join(lines))
    with (run / "reliability.png").open("xb") as output:
        fig.savefig(output, format="png", dpi=175)


if __name__ == "__main__":
    main()
