"""Compare official masks and screen scene candidates without changing any labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.data_quality.review_smoke import draw, packet, save, title
from scripts.prepare_warehouse import label_row


def get(path):
    return json.loads(path.read_bytes())


def mask_at(labels, width, height, size):
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    for item in labels:
        for polygon in item["segmentation"]:
            points = np.asarray(polygon).reshape(-1, 2) * [size[0] / width, size[1] / height]
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


def make_sheets(output, name, panels, limit=6):
    for start in range(0, len(panels), limit):
        rows = panels[start:start+limit]
        save(output / f"{name}_{start//limit+1:02d}.jpg", np.vstack(rows))


def audit(source, derived, prior, mapping_path, output):
    official = get(source / "train.json")
    by_id = {i["id"]: i for i in official["annotations"]}
    mapping = get(mapping_path)
    for row in mapping:
        a, b = [by_id[row[key]] for key in ("retain", "proposed_suppress")]
        if any(a[k] != b[k] for k in ("image_id", "category_id", "bbox", "segmentation")):
            raise ValueError("Original annotations disagree")
    images = {i["id"]: i for i in official["images"]}
    chosen = {row["id"] for row in prior["records"]}
    labels = defaultdict(list)
    for annotation in official["annotations"]:
        if annotation["image_id"] in chosen and annotation["category_id"] == 2:
            labels[annotation["image_id"]].append(annotation)
    del official
    findings, panels = [], []
    for record in prior["records"]:
        if not record["duplicate_box_rows"]:
            continue
        image_id = record["id"]
        w, h = images[image_id]["width"], images[image_id]["height"]
        groups = defaultdict(list)
        for annotation in labels[image_id]:
            box = tuple(np.asarray(label_row(annotation, w, h, "detect"), dtype=np.float32))
            groups[box].append(annotation)
        image = cv2.imread(str(source / "images" / record["file"]))
        if image is None or image.shape[:2] != (h, w):
            raise ValueError(f"Source image failed verification: {record['file']}")
        for group in groups.values():
            if len(group) < 2:
                continue
            first, *rest = sorted(group, key=lambda item: item["id"])
            first_mask = mask_at([first], w, h, (w, h))
            for second in rest:
                second_mask = mask_at([second], w, h, (w, h))
                exact = first["bbox"] == second["bbox"] and first["segmentation"] == second["segmentation"]
                pair = f"T{len(findings)+1:02d}"
                x, y, bw, bh = first["bbox"]
                pad = max(20, round(max(bw, bh)*.2))
                x1, y1 = max(0, int(x)-pad), max(0, int(y)-pad)
                x2, y2 = min(w, int(x+bw)+pad), min(h, int(y+bh)+pad)
                views = []
                for item, color in ((first, (50, 220, 50)), (second, (230, 50, 250))):
                    overlay = image.copy()
                    draw(overlay, item, color, 2)
                    save(output / f"{pair}_{item['id']}_native_crop.png", overlay[y1:y2, x1:x2])
                    views.append(title(cv2.resize(overlay[y1:y2, x1:x2], (260, 150)),
                                       f"{pair} / {record['file']} / #{item['id']}"))
                panels.append(np.hstack(views))
                findings.append({
                    "pair": pair, "image_id": image_id, "image": record["file"],
                    "annotation_ids": [first["id"], second["id"]],
                    "boxes": [first["bbox"], second["bbox"]],
                    "same_box": first["bbox"] == second["bbox"],
                    "identical_polygons": first["segmentation"] == second["segmentation"],
                    "mask_iou": iou(first_mask, second_mask), "exact_geometry": exact,
                    "proposal": "suppress higher ID in candidate only" if exact else "human review",
                })
    make_sheets(output, "target_comparisons", panels)
    train_lookup = {row["file"]: row["id"] for row in prior["records"]}
    train_masks, val_masks = {}, {}
    ranked = []
    for train, val, distance in prior["candidates"]:
        train_id = train_lookup[train]
        if not labels[train_id]:
            continue
        if val not in val_masks:
            data = packet(derived, "val", val)
            if not data["annotations"]:
                val_masks[val] = None
            else:
                val_masks[val] = mask_at(data["annotations"], data["image"]["width"],
                                         data["image"]["height"], (128, 96))
        if val_masks[val] is None:
            continue
        if train not in train_masks:
            info = images[train_id]
            train_masks[train] = mask_at(labels[train_id], info["width"], info["height"], (128, 96))
        ranked.append({"train": train, "val": val, "distance": distance,
                       "foreground_iou": iou(train_masks[train], val_masks[val]) or 0})
    ranked.sort(key=lambda row: (-row["foreground_iou"], row["distance"]))
    # Show both area-layout matches and the tightest image hashes, limiting repeats.
    chosen_scenes = []
    for order in (ranked, sorted(ranked, key=lambda row: (row["distance"], -row["foreground_iou"]))):
        used = set()
        for item in order:
            if item["train"] in used or item in chosen_scenes:
                continue
            used.add(item["train"])
            chosen_scenes.append(item)
            if len(used) == 6:
                break
    panes = []
    for index, item in enumerate(chosen_scenes, 1):
        item["review_id"] = f"S{index:02d}"
        pair = []
        for split, path in (("train", source / "images" / item["train"]),
                            ("val", derived / "images/val" / item["val"])):
            image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
            pair.append(title(cv2.resize(image, (310, 235)), f"S{index:02d} {split} {path.name}"))
        panes.append(np.hstack(pair))
    make_sheets(output, "scene_priority", panes, limit=4)
    return {"status": "not_frozen", "records": prior["records"], "class_counts": prior["class_counts"],
            "original_seven_mapping": mapping, "repeated_targets": findings,
            "screening_hits": len(prior["candidates"]), "both_positive_hits": len(ranked),
            "scene_priority": chosen_scenes, "scene_independence": "UNKNOWN"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "derived", "prior", "mapping", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    result = audit(args.source, args.derived, get(args.prior), args.mapping, args.output)
    (args.output / "measurements.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
