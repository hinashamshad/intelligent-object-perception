"""Generate review artifacts and check an unfrozen official-train candidate list."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.data_quality.audit_smoke import digest_image
from scripts.data_quality.review_smoke import packet, save, title
from scripts.prepare_armbench_smoke import invalid_polygon
from scripts.prepare_warehouse import label_row
from scripts.train import valid_geometry


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def compare(derived, audit, previous, output):
    used = {(row["train"], row["val"]) for row in previous["priority_review"]}
    panels, rows = [], []
    for train, val, distance in audit["dhash_pairs_at_most_5_bits"]:
        if (train, val) in used:
            continue
        a, b = packet(derived, "train", train), packet(derived, "val", val)
        if not a["annotations"] or not b["annotations"]:
            continue
        index = len(rows)+1
        pair = f"R{index:02d}"
        names = [a["image"]["file_name"], b["image"]["file_name"]]
        panes = []
        for split, file, name in zip(("train", "val"), (train, val), names, strict=True):
            image = cv2.imread(str(derived / "images" / split / file), cv2.IMREAD_REDUCED_COLOR_4)
            panes.append(title(cv2.resize(image, (280, 215)), f"{pair} {split} {name}"))
        panels.append(np.hstack(panes))
        rows.append({"id": pair, "train": names[0], "validation": names[1], "distance": distance})
    for start in range(0, len(panels), 8):
        group = panels[start:start+8]
        save(output / f"pairs_{start//8+1:02d}.jpg",
             np.vstack([np.hstack(group[i:i+2]) for i in range(0, len(group), 2)]))
    write(output / "remaining_pairs.json", rows)


def propose(source, derived, previous, output):
    groups = [row for row in previous["pairs"] if row["split"] == "train"]
    wanted = {i for row in groups for i in row["annotation_ids"]}
    originals = {row["id"]: row for row in source["annotations"] if row["id"] in wanted}
    mapping, drops = [], defaultdict(set)
    for row in groups:
        keep, drop = sorted(row["annotation_ids"])
        a, b = originals[keep], originals[drop]
        if any(a[k] != b[k] for k in ("image_id", "bbox", "category_id", "segmentation")):
            raise ValueError(f"Targets differ: {keep}, {drop}")
        drops[row["file"]].add(drop)
        mapping.append({"image": row["source"], "image_id": a["image_id"],
                        "retain": keep, "proposed_suppress": drop})
    folder = output / "proposed_labels"
    folder.mkdir()
    for name, ids in drops.items():
        stem = Path(name).stem
        original = packet(derived, "train", name)["annotations"]
        rows = (derived / "labels/train" / f"{stem}.txt").read_text().splitlines()
        kept = [line for line, item in zip(rows, original, strict=True) if item["id"] not in ids]
        (folder / f"{stem}.txt").write_text("\n".join(kept)+"\n", encoding="utf-8")
    write(output / "proposed_label_mapping.json", mapping)


def sample(source, derived, data, output):
    ids = Counter(row["id"] for row in data["images"])
    eligible = {row["id"]: row for row in data["images"]
                if ids[row["id"]] == 1 and row["id"] not in {12296, 19784, 22738}}
    selected = random.Random(0).sample(sorted(eligible), 128)
    labels = defaultdict(list)
    for row in data["annotations"]:
        if row["category_id"] == 2 and row["image_id"] in eligible:
            labels[row["image_id"]].append(row)
    val = sorted((derived / "images/val").glob("*.jpg"))
    fingerprints, hashes, val_sources = [], set(), set()
    for path in val:
        image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
        fingerprints.append(digest_image(image))
        val_sources.add(packet(derived, "val", path.name)["image"]["file_name"])
        with path.open("rb") as stream:
            hashes.add(hashlib.file_digest(stream, "sha256").hexdigest())
    fingerprints = np.asarray(fingerprints)
    records, candidates = [], []
    for i in selected:
        image = eligible[i]
        name = image["file_name"]
        path = source / "images" / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in hashes or name in val_sources:
            raise ValueError(f"Duplicate image or validation overlap: {name}")
        hashes.add(digest)
        pixels = cv2.imread(str(path))
        w, h = image["width"], image["height"]
        if pixels is None or pixels.shape[:2] != (h, w):
            raise ValueError(f"Wrong image dimensions: {name}")
        boxes, annotation_ids = set(), set()
        for label in labels[i]:
            box = label_row(label, w, h, "detect")
            if (label["id"] in annotation_ids or label.get("iscrowd")
                    or not valid_geometry(box, "detect") or invalid_polygon(label, w, h)):
                raise ValueError(f"Invalid annotation: {label['id']}")
            annotation_ids.add(label["id"])
            boxes.add(tuple(np.asarray(box, dtype=np.float32)))
        small = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
        distances = np.count_nonzero(fingerprints != digest_image(small), axis=1)
        candidates.extend([name, val[j].name, int(distances[j])] for j in np.flatnonzero(distances <= 5))
        records.append({"id": i, "split": "train", "file": name, "sha256": digest,
                        "objects": len(annotation_ids),
                        "duplicate_box_rows": len(annotation_ids)-len(boxes)})
    write(output / "provisional_128_audit.json", {
        "status": "not_frozen", "seed": 0, "records": records,
        "class_counts": {"Object": sum(r["objects"] for r in records)},
        "validation_images_screened": len(val), "candidates": candidates,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "derived", "audit", "previous", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    previous = read(args.previous)
    compare(args.derived, read(args.audit), previous, args.output)
    data = read(args.source / "train.json")
    propose(data, args.derived, previous, args.output)
    print("Review sheets and label proposal saved; screening provisional sample.", flush=True)
    sample(args.source, args.derived, data, args.output)
