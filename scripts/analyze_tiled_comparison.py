"""Score and visualize the paired tiled comparison from saved exports."""
import argparse
import json
from pathlib import Path
from collections import Counter
from statistics import mean, stdev

import cv2
import matplotlib
import numpy as np

from scripts.tiled_comparison import CONFIGS, RESULTS, read, save
from src.evaluation import detection_matching as RULES

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def score(root, folder):
    groups = ("overall", "small", "medium", "large", "high_clutter")
    events = {g: RULES.bucket() for g in groups}
    totals, fixed, removed, receptive = Counter(), Counter(), Counter(), Counter()
    with (folder / "predictions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            gt = RULES.targets(root / "inputs/labels/val" / Path(row["image"]).with_suffix(".txt").name,
                               row["height_width"])
            size = RULES.sizes(gt, row["height_width"])
            clutter = len(gt) >= 13
            totals.update(size)
            totals["overall"] += len(gt)
            if clutter:
                totals["high_clutter"] += len(gt)
            boxes, scores, decisions = RULES.classify(row, gt)
            predicted_sizes = RULES.sizes(boxes, row["height_width"])
            for confidence, (target, duplicate), predicted_size in zip(scores, decisions, predicted_sizes):
                tags = ["overall", str(size[target] if target is not None else predicted_size)]
                if clutter:
                    tags.append("high_clutter")
                for group in tags:
                    events[group][float(confidence)][int(target is None)] += 1
                if confidence >= .25:
                    fixed["tp" if target is not None else "fp"] += 1
                    fixed["duplicates"] += duplicate
            if "windows" in row:
                removed.update(before=row["before"], after=row["after"])
                receptive["merge_seconds"] += row["merge_seconds"]
    summary, curves = {}, {}
    for group in groups:
        precision, recall = RULES.curves(events[group], totals[group])
        passing = recall[precision >= .50]
        summary[group] = {"targets": totals[group], "recall_at_50": float(passing.max()) if passing.size else None}
        if group in ("overall", "small"):
            curves[group] = [recall.tolist(), precision.tolist()]
    return {"strata": summary, "fixed": dict(fixed), "merge": dict(removed | receptive)}, curves


def image_panel(root, run):
    data = read(run / "tile_preview.json")
    name = read(run / "resources.json")["preview_image"]
    full = run.parent / "s0_e12_full/predictions.jsonl"
    with full.open() as f:
        standard = next(r for line in f if (r := json.loads(line))["image"] == name)
    path = root / "inputs/images/val" / name
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    local = []
    for win, boxes, scores in zip(data["windows"], data["local_boxes"], data["local_scores"]):
        local.extend((np.array(b) + [win[0],win[1],win[0],win[1]], score) for b,score in zip(boxes,scores))
    panels = []
    for title, predictions, windows in (
        ("Tile boundaries", [], data["windows"]),
        ("Full frame", zip(standard["boxes"], standard["scores"]), []),
        ("Before cross-tile merge", local, []),
        ("After cross-tile merge", zip(data["merged_boxes"], data["merged_scores"]), []),
    ):
        panel = image.copy()
        for box in windows:
            x,y,u,v = box
            cv2.rectangle(panel, (x,y),(u,v),(255,180,0),4)
        for box, confidence in predictions:
            if confidence >= .10:
                x,y,u,v = np.rint(box).astype(int)
                cv2.rectangle(panel,(x,y),(u,v),(0,255,100),4)
        panel = cv2.resize(panel,(550,round(550*panel.shape[0]/panel.shape[1])))
        panel = cv2.copyMakeBorder(panel, 42,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(panel, f"{title} | {name} | score ≥0.10".replace("≥", ">="),
                    (10,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        panels.append(panel)
    cv2.imencode(".jpg", np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:]))))[1].tofile(root/"example.jpg")
    x, y, u, v = data["windows"][0]
    cv2.imencode(".jpg", image[y:v,x:u])[1].tofile(root/"example_crop.jpg")


def main(root):
    pairs, curves = {}, {}
    for seed in range(4):
        for epoch in (3,12):
            key = f"s{seed}_e{epoch}"
            arms = {}
            for arm in CONFIGS:
                folder = root / f"{key}_{arm}"
                if not (folder / "metrics.json").exists():
                    continue
                diag, curve = score(root, folder)
                arms[arm] = diag | {"native": read(folder / "metrics.json"), "memory": read(folder / "resources.json")}
                curves[key,arm] = curve
            pairs[key] = arms
    aggregate = {}
    for arm in CONFIGS:
        if arm == "full":
            continue
        vals = {}
        for group in ("overall","small","high_clutter"):
            rates = [(v["full"]["strata"][group]["recall_at_50"],v[arm]["strata"][group]["recall_at_50"])
                     for k,v in pairs.items() if k.endswith("e12") and "full" in v and arm in v]
            changes = [b-a for a,b in rates if a is not None and b is not None]
            vals[group] = {"pairs":len(changes), "mean_gain":mean(changes) if changes else None,
                           "sd":stdev(changes) if len(changes)>1 else None,
                           "relative_mean_gain": (mean(changes)/mean(a for a,b in rates if a is not None and b is not None)
                                                  if changes and sum(a for a,b in rates if a is not None and b is not None) else None)}
        vals["budget_passes"] = sum(v[arm]["native"]["p95_forward_ms"] <= 4*v["full"]["native"]["p95_forward_ms"]
                                   for v in pairs.values() if "full" in v and arm in v)
        aggregate[arm] = vals
    save(root / "comparison.json", {"pairs": pairs, "epoch12_aggregates": aggregate})
    fig, axes = plt.subplots(2, 2, figsize=(11,8))
    for arm in CONFIGS:
        points = [(seed,pairs[f"s{seed}_e12"][arm]) for seed in range(4) if arm in pairs[f"s{seed}_e12"]]
        if not points:
            continue
        axes[0,0].plot([s for s,_ in points], [p["strata"]["overall"]["recall_at_50"] for _,p in points], marker="o", label=arm)
        axes[0,1].plot([s for s,_ in points], [p["native"]["p95_forward_ms"] for _,p in points], marker="o", label=arm)
        axes[1,0].plot([s for s,_ in points], [p["memory"]["peak_rss_bytes"]/2**20 for _,p in points], marker="o", label=arm)
        if ("s0_e12",arm) in curves:
            recall, precision = curves["s0_e12",arm]["overall"]
            axes[1,1].plot(recall,precision,label=arm)
    for ax, title, x, y in zip(axes.flat, ["Recall at ≥50% precision","P95 forward latency","Peak sampled memory","Seed 0, epoch 12"],
                              ["Seed","Seed","Seed","Recall"],["Recall","ms per source image","MiB","Precision"]):
        ax.set(title=title,xlabel=x,ylabel=y)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=165)
    run = root / "s0_e12_tile1024_o20"
    if (run / "tile_preview.json").is_file():
        image_panel(root,run)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

