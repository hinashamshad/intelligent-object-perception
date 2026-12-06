"""Generate read-only comparison evidence for duplicate labels and image candidates."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def title(image, label):
    cv2.rectangle(image, (0, 0), (image.shape[1], 25), (20, 20, 20), -1)
    cv2.putText(image, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 255, 255), 1)
    return image


def draw(image, annotation, color, thickness):
    x, y, w, h = annotation["bbox"]
    cv2.rectangle(image, (round(x), round(y)), (round(x+w), round(y+h)), color, thickness)
    for p in annotation["segmentation"]:
        cv2.polylines(image, [np.rint(p).astype(np.int32).reshape(-1, 2)], True, color, thickness)


def packet(root, split, name):
    return json.loads((root / "original_polygons" / split / (Path(name).stem + ".json")).read_text())


def review(root, audit, output):
    output.mkdir(parents=True, exist_ok=False)
    annotations, tiles = [], []
    colors = ((75, 220, 50), (230, 65, 245))
    for entry in audit["duplicate_box_groups"]:
        split, name = entry["split"], entry["file"]
        source = packet(root, split, name)
        ids = entry["annotation_ids"]
        records = {item["id"]: item for item in source["annotations"]}
        a, b = (records[i] for i in ids)
        result = {**entry, "bbox_a": a["bbox"], "bbox_b": b["bbox"],
                  "same_bbox_in_source": a["bbox"] == b["bbox"]}
        if split == "val" and not entry["identical_raster_masks"]:
            tag = f"V{len(tiles)+1:02d}"
            full = cv2.imread(str(root / "images" / split / name))
            combined = full.copy()
            for annotation, color in zip((a, b), colors, strict=True):
                draw(combined, annotation, color, 2)
            save(output / f"{tag}_native_overlay.png", combined)
            x, y, w, h = a["bbox"]
            pad = max(24, round(max(w, h) * .3))
            x1, y1 = max(0, int(x)-pad), max(0, int(y)-pad)
            x2 = min(full.shape[1], int(np.ceil(x+w))+pad)
            y2 = min(full.shape[0], int(np.ceil(y+h))+pad)
            panes = []
            for annotation, color in zip((a, b), colors, strict=True):
                overlay = full.copy()
                draw(overlay, annotation, color, max(1, round(max(w, h)/150)))
                crop = overlay[y1:y2, x1:x2]
                height, width = crop.shape[:2]
                scale = min(240 / width, 185 / height)
                resized = cv2.resize(crop, (max(1, round(width*scale)), max(1, round(height*scale))))
                tile = np.zeros((212, 240, 3), dtype=np.uint8)
                tile[27:27+resized.shape[0], :resized.shape[1]] = resized
                panes.append(title(tile, f"{tag} / #{annotation['id']}"))
            tiles.append(np.hstack(panes))
            result.update(pair=tag, overlay=f"{tag}_native_overlay.png")
        annotations.append(result)
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    save(output / "mask_different_contact_sheet.jpg", sheet)
    counts = {}
    for split in ("train", "val"):
        for path in (root / "labels" / split).glob("*.txt"):
            counts[split, path.stem + ".jpg"] = len(path.read_text().splitlines())
    candidates = []
    for train, val, distance in audit["dhash_pairs_at_most_5_bits"]:
        a, b = counts["train", train], counts["val", val]
        group = "both_positive" if a and b else ("one_positive" if a or b else "both_empty_labels")
        candidates.append({"train": train, "val": val, "distance": distance,
                           "train_objects": a, "val_objects": b, "screen_group": group})
    candidates.sort(key=lambda x: (x["screen_group"] != "both_positive", x["distance"]))
    with (output / "near_duplicate_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    chosen = candidates[:12]
    tiles = []
    for index, item in enumerate(chosen, 1):
        panes = []
        for split in ("train", "val"):
            frame = cv2.imread(str(root / "images" / split / item[split]))
            panes.append(title(cv2.resize(frame, (320, 260)),
                               f"P{index:02d} {split} {item[split]} / {item[split+'_objects']} objects"))
        tiles.append(np.hstack(panes))
    for start in range(0, len(tiles), 4):
        save(output / f"positive_candidates_{start//4+1:02d}.jpg",
             np.vstack(tiles[start:start+4]))
    labelme = root.parent.parent / "extracted/armbench-segmentation-0.1/mix-object-tote/annotations"
    samples = []
    for item in chosen[:2]:
        for split in ("train", "val"):
            source = packet(root, split, item[split])["image"]
            original = labelme / Path(source["file_name"]).with_suffix(".json")
            if original.is_file():
                d = json.loads(original.read_text(encoding="utf-8-sig"))
                samples.append({"file": original.name, "keys": sorted(d), "flags": d.get("flags")})
    return {"pairs": annotations, "candidate_groups": dict(Counter(
        row["screen_group"] for row in candidates)), "priority_review": chosen,
        "labelme_metadata_samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = review(args.root, json.loads(args.audit.read_text()), args.output)
    (args.output / "review_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
