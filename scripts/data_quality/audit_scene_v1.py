"""Compare every approved train image with every primary validation image."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.data_quality.audit_smoke import digest_image
from scripts.data_quality.final_pilot_audit import mask_at
from scripts.data_quality.review_smoke import save, title

SIZE = (32, 24)
EXIF = {271: "make", 272: "model", 306: "datetime", 36867: "datetime_original",
        36868: "datetime_digitized", 42016: "image_unique_id", 42033: "body_serial_number"}


def read(path):
    return json.loads(path.read_bytes())


def describe(path, row, annotations):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"Image bytes differ from approved manifest: {path}")
    with Image.open(io.BytesIO(data)) as im:
        tags = im.getexif()
        embedded = tags.get_ifd(34665) if 34665 in tags else {}
        present = sorted(name for key, name in EXIF.items() if tags.get(key) or embedded.get(key))
        if 34853 in tags:
            present.append("gps_ifd")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
    if image is None:
        raise ValueError(f"Image cannot be decoded: {path}")
    thumbnail = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    h, w = image.shape[:2]
    # Native dimensions are carried by COCO records, not inferred from reduced JPEG dimensions.
    masks = mask_at(annotations, row.get("width", w*8), row.get("height", h*8), SIZE)
    return {
        "file": row["source_file"], "path": str(path), "sha256": digest,
        "object_count": len(annotations), "metadata_fields": present,
    }, thumbnail, digest_image(image), masks.astype(bool)


def load_splits(root, validation):
    train_rows = read(root / "manifest.json")
    native = read(root / "train_native_annotations.json")
    train_images = {row["id"]: row for row in native["images"]}
    train_labels = {}
    for label in native["annotations"]:
        train_labels.setdefault(label["image_id"], []).append(label)
    with (validation / "smoke_dataset_manifest.csv").open(newline="", encoding="utf8") as stream:
        val_rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    features = {}
    for split, rows, base in (("train", train_rows, root), ("val", val_rows, validation)):
        info, colors, hashes, masks = [], [], [], []
        for row in rows:
            path = base / row["derived_file"]
            if split == "train":
                image_id = row["source_image_id"]
                src = train_images[image_id]
                annotations = train_labels.get(image_id, [])
            else:
                packet = read(base / "original_polygons/val" / (path.stem + ".json"))
                src, annotations = packet["image"], packet["annotations"]
            if str(src["id"]) != str(row["source_image_id"]) or src["file_name"] != row["source_file"]:
                raise ValueError(f"Source membership mismatch: {path}")
            record, color, fingerprint, foreground = describe(path, row | src, annotations)
            info.append(record)
            colors.append(color)
            hashes.append(fingerprint)
            masks.append(foreground)
        features[split] = (info, np.asarray(colors), np.asarray(hashes), np.asarray(masks))
        print(f"Read and verified {len(rows)} {split} images", flush=True)
    return features


def compare(features, output):
    train, tc, th, tm = features["train"]
    validation, vc, vh, vm = features["val"]
    exact = []
    hash_hits, flat_hits, ranked = [], [], []
    for i, src in enumerate(train):
        distance = np.count_nonzero(vh != th[i], axis=1)
        pixel = np.abs(vc-tc[i]).mean(axis=(1,2,3))
        common = (vm & tm[i]).sum(axis=(1,2))
        area = (vm | tm[i]).sum(axis=(1,2))
        overlap = common / np.maximum(area, 1)
        foreground = (np.abs(vc-tc[i]).mean(axis=3)*(vm | tm[i])).sum(axis=(1,2)) / np.maximum(area, 1)
        valid = np.asarray([r["object_count"] > 0 for r in validation]) & (src["object_count"] > 0)
        # Rank by foreground color disagreement with an explicit layout penalty.
        cost = foreground + 0.25*(1-overlap)
        best = sorted(np.flatnonzero(valid), key=lambda j: (cost[j], pixel[j], j))[:3]
        selected = set(best) | set(np.flatnonzero(distance <= 5)) | set(np.flatnonzero(pixel <= .025))
        rows = {}
        for j in sorted(selected):
            rows[j] = {"train":src["file"], "val":validation[j]["file"],
                       "train_path":src["path"], "val_path":validation[j]["path"],
                       "train_objects":src["object_count"], "val_objects":validation[j]["object_count"],
                       "dhash_hamming":int(distance[j]), "thumbnail_mae":float(pixel[j]),
                       "foreground_layout_iou":float(overlap[j]), "foreground_cost":float(cost[j])}
        hash_hits.extend(rows[j] for j in np.flatnonzero(distance <= 5))
        flat_hits.extend(rows[j] for j in np.flatnonzero(pixel <= .025))
        ranked.extend(rows[j] for j in best)
        exact.extend([src["file"], row["file"]] for row in validation if row["sha256"] == src["sha256"])

    # Inspect leading examples per visual criterion with one pair per train image within each stratum.
    selected, used = [], set()
    for category, items, key in (
        ("foreground", ranked, "foreground_cost"),
        ("thumbnail", flat_hits, "thumbnail_mae"),
        ("perceptual", hash_hits, "dhash_hamming"),
    ):
        per_train = set()
        for row in sorted(items, key=lambda r: (not(r["train_objects"] and r["val_objects"]),
                                                 r[key], r["thumbnail_mae"])):
            identity = (row["train"], row["val"])
            if identity in used or row["train"] in per_train:
                continue
            used.add(identity)
            per_train.add(row["train"])
            selected.append(row | {"stratum":category, "id":f"S{len(selected)+1:02d}"})
            if len(per_train) == 6:
                break
    panels = []
    for row in selected:
        pair = []
        for split in ("train","val"):
            im = cv2.imread(row[split+"_path"], cv2.IMREAD_REDUCED_COLOR_4)
            pair.append(title(cv2.resize(im, (300, 220)), f"{row['id']} {split} {row[split]}"))
        panels.append(np.hstack(pair))
    for i in range(0, len(panels), 6):
        chunk = panels[i:i+6]
        if len(chunk) % 2:
            chunk.append(np.zeros_like(chunk[0]))
        save(output / f"scenes_{i//6+1:02d}.jpg", np.vstack(
            [np.hstack(chunk[j:j+2]) for j in range(0,len(chunk),2)]))
    return {"train_images":len(train), "validation_images":len(validation),
            "comparisons":len(train)*len(validation), "exact_cross_split":exact,
            "within_train_duplicate_bytes":len(train)-len({r["sha256"] for r in train}),
            "within_validation_duplicate_bytes":len(validation)-len({r["sha256"] for r in validation}),
            "capture_metadata":{s:dict(Counter(field for row in features[s][0]
                                              for field in row["metadata_fields"])) for s in features},
            "dhash_hits":hash_hits, "low_thumbnail_difference_hits":flat_hits,
            "foreground_top3_per_train":ranked, "visual_sample":selected,
            "parameters":{"jpeg_reduction":8,"thumbnail_wh":SIZE,"dhash_max_hamming":5,
                          "thumbnail_mae_max":.025,"foreground_layout_penalty":.25,
                          "visual_examples_per_stratum":6}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "validation", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    report = compare(load_splits(args.dataset, args.validation), args.output)
    (args.output / "scene_audit.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
