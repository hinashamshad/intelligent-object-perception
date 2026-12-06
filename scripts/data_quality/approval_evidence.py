"""Recheck COCO records and prepare a stratified scene review without editing labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.data_quality.final_pilot_audit import iou, mask_at
from scripts.data_quality.review_smoke import packet, save, title


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "derived", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    audit = read(Path("results/dataset_audit/final_pilot_audit.json"))
    prev = read(Path("results/dataset_audit/annotation_review/review_evidence.json"))
    wanted = {i for row in audit["repeated_targets"] for i in row["annotation_ids"]}
    source = read(args.source / "train.json")
    train_images = {row["id"]: row for row in source["images"]}
    train = {row["id"]: row for row in source["annotations"] if row["id"] in wanted}
    del source
    records = []
    for row in audit["repeated_targets"]:
        a, b = [train[i] for i in row["annotation_ids"]]
        keys = {"id"}
        differences = [key for key in sorted((a.keys() | b.keys()) - keys) if a.get(key) != b.get(key)]
        if any(key in differences for key in ("image_id", "category_id", "bbox", "segmentation")):
            raise ValueError(f"Geometry mismatch for {row['pair']}")
        records.append({**row, "original_records": [a, b], "fields_differing_beyond_id": differences,
                        "retain": a["id"], "proposed_suppress": b["id"], "approval": "Pending"})
    val_json = read(args.source / "val.json")
    by_id = {row["id"]: row for row in val_json["annotations"]}
    val_images = {row["id"]: row for row in val_json["images"]}
    disputed = []
    for row in (row for row in prev["pairs"] if "pair" in row):
        a, b = [by_id[i] for i in row["annotation_ids"]]
        info = val_images[a["image_id"]]
        w, h = info["width"], info["height"]
        score = iou(mask_at([a], w, h, (w,h)), mask_at([b], w, h, (w,h)))
        if a["bbox"] != b["bbox"] or abs(score-row["mask_iou_against_first"][0]) > 1e-10:
            raise ValueError(f"Stored comparison differs for {row['pair']}")
        disputed.append({**row, "original_records": [a,b], "original_image": str(args.source / "images" / info["file_name"]),
                         "recalculated_iou": score, "approval": "Pending"})
    prior = read(Path("results/dataset_audit/pilot_readiness_followup/provisional_128_audit.json"))
    reviewed = {(row["train"], row["val"]) for row in audit["scene_priority"]}
    selected = {}
    val_paths = {}
    objects = {row["file"]: row["objects"] for row in prior["records"]}
    for train_name, val_name, distance in sorted(prior["candidates"], key=lambda r: (r[2], r[0], r[1])):
        if (train_name,val_name) in reviewed:
            continue
        if val_name not in val_paths:
            p = packet(args.derived, "val", val_name)
            val_paths[val_name] = (p["image"]["file_name"], len(p["annotations"]))
        positive = bool(objects[train_name] and val_paths[val_name][1])
        if train_name not in selected or (positive and not selected[train_name][2]):
            selected[train_name] = (val_name, distance, positive)
    scene, panels = [], []
    for index, (train_name, (val_name, distance, positive)) in enumerate(sorted(selected.items()), 1):
        val_original = val_paths[val_name][0]
        views, exif = [], []
        for split, filename in (("train", train_name), ("val", val_original)):
            path = args.source / "images" / filename
            with Image.open(path) as im:
                data = im.getexif()
                exif.append({str(k): str(data[k]) for k in (306, 36867, 36868, 42016) if k in data})
            image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
            views.append(title(cv2.resize(image, (240, 175)), f"Q{index:02d} {split} {filename}"))
        panels.append(np.hstack(views))
        scene.append({"id": f"Q{index:02d}", "train": train_name, "val": val_original,
                      "derived_val": val_name, "hash_distance": distance, "both_positive": positive,
                      "exif_capture_tags": exif})
    for start in range(0, len(panels), 6):
        group = panels[start:start+6]
        if len(group) % 2:
            group = [*group, np.zeros_like(group[0])]
        save(args.output / f"scene_sample_{start//6+1:02d}.jpg",
             np.vstack([np.hstack(group[i:i+2]) for i in range(0,len(group),2)]))
    report = {"train": records, "validation": disputed, "scene_sample": scene,
              "train_image_keys": sorted({k for row in train_images.values() for k in row}),
              "val_image_keys": sorted({k for row in val_images.values() for k in row})}
    (args.output / "source_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
