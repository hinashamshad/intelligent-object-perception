"""Build a traceable Object-only ARMBench smoke dataset without changing the release."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from scripts.audit_warehouse import read_image
from scripts.prepare_warehouse import label_row
from scripts.train import valid_geometry

FIELDS = ("split", "record_type", "source_image_id", "source_file", "annotation_id", "reason")
OBJECT = 2


def invalid_polygon(annotation, width, height):
    parts = annotation.get("segmentation")
    if not isinstance(parts, list) or not parts:
        return True
    for part in parts:
        points = np.asarray(part, dtype=float).reshape(-1)
        scale = np.resize([width, height], points.shape)
        if not valid_geometry((0, *(points / scale)), "segment"):
            return True
    return False


def prepare_split(source, split, stage, excluded, manifest, seen, limit, seed):
    path = source / f"{split}.json"
    raw = path.read_bytes()
    dataset = json.loads(raw)
    source_digest = hashlib.sha256(raw).hexdigest()
    del raw
    category = [row for row in dataset["categories"] if row["id"] == OBJECT]
    if len(category) != 1 or category[0]["name"] != "Object":
        raise ValueError(f"Unexpected source category schema in {split}")
    tally = Counter()

    def omit(record_type, image_id, filename, annotation_id, reason):
        excluded.writerow(dict(zip(
            FIELDS, (split, record_type, image_id, filename, annotation_id, reason), strict=True
        )))
        tally[f"{record_type}: {reason}"] += 1

    by_id = defaultdict(list)
    for row in dataset["images"]:
        by_id[row["id"]].append(row)
    by_image = defaultdict(list)
    annotation_ids = Counter(row["id"] for row in dataset["annotations"])
    for annotation in dataset["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    eligible = {}
    for image_id, rows in by_id.items():
        if len(rows) != 1:
            for row in rows:
                filename = row["file_name"]
                reason = "ambiguous_duplicate_image_id"
                if not (source / "images" / filename).is_file():
                    reason += ";missing_jpeg"
                if not (source / "annotations" / Path(filename).with_suffix(".json")).is_file():
                    reason += ";missing_labelme"
                omit("image", image_id, filename, "", reason)
            for annotation in by_image[image_id]:
                omit("annotation", image_id, "", annotation["id"], "ambiguous_image_ownership")
            continue
        image, = rows
        filename = image["file_name"]
        width, height = image["width"], image["height"]
        labels = by_image[image_id]
        bad_object = False
        good = []
        for label in labels:
            bad_mask = invalid_polygon(label, width, height)
            if label["category_id"] != OBJECT:
                reason = "non_object_category;invalid_polygon" if bad_mask else "non_object_category"
                omit("annotation", image_id, filename, label["id"], reason)
                continue
            if annotation_ids[label["id"]] != 1 or label.get("iscrowd") or bad_mask:
                bad_object = True
                reason = ("invalid_polygon" if bad_mask else
                          "duplicate_annotation_id_or_crowd")
                omit("annotation", image_id, filename, label["id"], reason)
                continue
            box = label_row(label, width, height, "detect")
            if not valid_geometry(box, "detect"):
                bad_object = True
                omit("annotation", image_id, filename, label["id"], "invalid_bbox")
                continue
            good.append(label)
        if bad_object:
            omit("image", image_id, filename, "", "unresolved_object_label")
            for label in good:
                omit("annotation", image_id, filename, label["id"], "image_has_unresolved_object_label")
            continue
        eligible[image_id] = (image, good)

    for image_id in by_image.keys() - by_id.keys():
        for label in by_image[image_id]:
            omit("annotation", image_id, "", label["id"], "undeclared_image_id")

    selected = set(eligible)
    if split == "train":
        selected = set(random.Random(seed).sample(sorted(eligible), min(limit, len(eligible))))
    for folder in ("images", "labels", "original_polygons"):
        (stage / folder / split).mkdir(parents=True)
    retained = 0
    for image_id, (image, labels) in eligible.items():
        filename = image["file_name"]
        if image_id not in selected:
            omit("image", image_id, filename, "", "outside_seeded_training_sample")
            for label in labels:
                omit("annotation", image_id, filename, label["id"], "outside_seeded_training_sample")
            continue
        image_root = (source / "images").resolve()
        original = (image_root / filename).resolve()
        if not original.is_relative_to(image_root) or not original.is_file():
            raise ValueError(f"Unexpected missing or out-of-root image: {original}")
        pixels, data = read_image(original)
        if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Image decode or dimension check failed: {original}")
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate image bytes: {split}/{filename} and {seen[digest]}")
        seen[digest] = (split, filename)
        name = f"{image_id:06d}.jpg"
        stem = Path(name).stem
        (stage / "images" / split / name).write_bytes(data)
        rows = [" ".join(format(value, ".12g") for value in label_row(
            label, image["width"], image["height"], "detect"
        )) for label in labels]
        (stage / "labels" / split / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")
        (stage / "original_polygons" / split / f"{stem}.json").write_text(
            json.dumps({"image": image, "annotations": labels}), encoding="utf-8"
        )
        manifest.writerow({
            "split": split, "source_image_id": image_id, "source_file": filename,
            "derived_file": f"images/{split}/{name}", "sha256": digest,
            "instances": len(labels), "annotation_ids": " ".join(str(a["id"]) for a in labels),
        })
        retained += len(labels)
    return {
        "source_images": len(dataset["images"]), "source_annotations": len(dataset["annotations"]),
        "source_json_sha256": source_digest, "retained_images": len(selected),
        "retained_annotations": retained, "exclusions": dict(tally),
    }


def validate(stage, report):
    seen_hashes = set()
    with (stage / "smoke_dataset_manifest.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    counts = Counter()
    for split in ("train", "val"):
        ids, annotation_ids = set(), set()
        for row in (record for record in records if record["split"] == split):
            image_path = stage / row["derived_file"]
            stem = image_path.stem
            with image_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != row["sha256"] or digest in seen_hashes:
                raise ValueError(f"Image digest mismatch or leakage: {image_path}")
            seen_hashes.add(digest)
            packet = json.loads((stage / "original_polygons" / split / f"{stem}.json").read_text())
            image = packet["image"]
            if image["id"] in ids or str(image["id"]) != row["source_image_id"]:
                raise ValueError(f"Invalid source ID mapping: {image_path}")
            ids.add(image["id"])
            lines = (stage / "labels" / split / f"{stem}.txt").read_text().splitlines()
            labels = packet["annotations"]
            if len(lines) != len(labels) or len(labels) != int(row["instances"]):
                raise ValueError(f"Mismatched label counts: {image_path}")
            for line, label in zip(lines, labels, strict=True):
                box = tuple(map(float, line.split()))
                expected = label_row(label, image["width"], image["height"], "detect")
                if (
                    not valid_geometry(box, "detect") or box[0] != 0
                    or not np.allclose(box, expected, rtol=0, atol=1e-10)
                    or label["image_id"] != image["id"] or label["category_id"] != OBJECT
                    or label["id"] in annotation_ids
                    or invalid_polygon(label, image["width"], image["height"])
                ):
                    raise ValueError(f"Invalid emitted label: {image_path}, {label['id']}")
                annotation_ids.add(label["id"])
            counts[split] += len(labels)
        if len(ids) != report[split]["retained_images"] or counts[split] != report[split]["retained_annotations"]:
            raise ValueError(f"Manifest counts do not match {split} report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=32, choices=range(1, 33))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source) or not source.is_dir():
        parser.error("Use an existing source and a new output directory outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        with (
            (stage / "smoke_dataset_exclusions.csv").open("w", newline="", encoding="utf-8") as exc,
            (stage / "smoke_dataset_manifest.csv").open("w", newline="", encoding="utf-8") as man,
        ):
            excluded = csv.DictWriter(exc, fieldnames=FIELDS)
            manifest = csv.DictWriter(man, fieldnames=(
                "split", "source_image_id", "source_file", "derived_file", "sha256",
                "instances", "annotation_ids",
            ))
            excluded.writeheader()
            manifest.writeheader()
            seen = {}
            report = {}
            for split in ("train", "val"):
                print(f"Preparing {split}", flush=True)
                report[split] = prepare_split(
                    source, split, stage, excluded, manifest, seen, args.limit, args.seed
                )
        validate(stage, report)
        config = {"path": str(output), "train": "images/train", "val": "images/val",
                  "names": {0: "Object"}}
        (stage / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        (stage / "validation.json").write_text(json.dumps({
            "status": "passed", "seed": args.seed, "training_limit": args.limit, "splits": report,
        }, indent=2), encoding="utf-8")
        stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
