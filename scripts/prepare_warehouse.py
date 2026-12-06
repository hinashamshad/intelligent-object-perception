"""Convert official warehouse COCO splits to a single-class YOLO dataset."""

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from ultralytics.data.converter import merge_multi_segment

from scripts.train import valid_geometry


def label_row(annotation, width, height, task):
    if task == "detect":
        x, y, w, h = annotation["bbox"]
        return (0, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
    polygons = annotation["segmentation"]
    if not isinstance(polygons, list) or not polygons:
        raise ValueError("Expected COCO polygon segmentation. RLE requires conversion first.")
    parts = [np.asarray(polygon, dtype=float).reshape(-1, 2) for polygon in polygons]
    for part in parts:
        if not valid_geometry((0, *(part / [width, height]).ravel()), "segment"):
            raise ValueError("Invalid instance polygon")
    if len(parts) > 1:
        parts = merge_multi_segment(polygons)
    return (0, *(np.concatenate(parts) / [width, height]).ravel())


def convert(images_root, splits, output, task, category_id=None, train_limit=None, seed=0):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    report = {}
    manifest = []
    with TemporaryDirectory(dir=output.parent) as staging:
        prepared = Path(staging) / "dataset"
        for split, annotations in splits.items():
            annotation_bytes = annotations.read_bytes()
            dataset = json.loads(annotation_bytes.decode("utf-8-sig"))
            images = {image["id"]: image for image in dataset["images"]}
            if not images or len(images) != len(dataset["images"]):
                raise ValueError(f"{split}: empty or duplicate image IDs")
            if category_id is not None and not any(
                entry["id"] == category_id for entry in dataset.get("categories", [])
            ):
                raise ValueError(f"{split}: category {category_id} not declared")
            declared_image_count = len(images)
            if split == "train" and train_limit is not None:
                selected_ids = random.Random(seed).sample(
                    sorted(images, key=str), min(train_limit, len(images))
                )
                selected = set(selected_ids)
            else:
                selected = images.keys()
            labels = defaultdict(list)
            skipped_crowds = 0
            excluded_categories = 0
            for item in dataset["annotations"]:
                image = images[item["image_id"]]
                if item["image_id"] not in selected:
                    continue
                if category_id is not None and item["category_id"] != category_id:
                    excluded_categories += 1
                    continue
                if item.get("iscrowd"):
                    skipped_crowds += 1
                    continue
                row = label_row(item, image["width"], image["height"], task)
                if not valid_geometry(row, task):
                    raise ValueError(f"Invalid annotation {item.get('id')} in {split}")
                labels[image["id"]].append(" ".join(format(value, ".10g") for value in row))
            image_dir = prepared / "images" / split
            label_dir = prepared / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            selected_images = (entry for entry in images.items() if entry[0] in selected)
            for index, (image_id, record) in enumerate(selected_images):
                source = (images_root / record["file_name"]).resolve()
                if not source.is_relative_to(images_root) or not source.is_file():
                    raise ValueError(f"Missing or out-of-root image: {source}")
                if source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError(f"Unsupported image format: {source}")
                with source.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest in seen and seen[digest] != split:
                    raise ValueError(f"Image content shared across splits: {source}")
                seen[digest] = split
                filename = f"{index:06d}{source.suffix.lower()}"
                shutil.copyfile(source, image_dir / filename)
                (label_dir / f"{index:06d}.txt").write_text(
                    "\n".join(labels[image_id]), encoding="utf-8"
                )
                manifest.append({
                    "split": split, "source_id": image_id, "source_file": record["file_name"],
                    "output_file": f"images/{split}/{filename}", "sha256": digest,
                    "instances": len(labels[image_id]),
                })
            report[split] = {
                "annotations": str(annotations), "images": len(selected),
                "source_images": declared_image_count,
                "annotations_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
                "instances": sum(map(len, labels.values())), "skipped_crowds": skipped_crowds,
                "source_category_id": category_id, "excluded_categories": excluded_categories,
            }
        config = {"path": str(output), "names": {0: "object"}}
        config.update({split: f"images/{split}" for split in splits})
        (prepared / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        with (prepared / "image_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        (prepared / "conversion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        prepared.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--category-id", type=int, help="Retain only this source COCO category ID")
    parser.add_argument("--train-limit", type=int, help="Sample only the official training split")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    splits = {split: getattr(args, split).resolve() for split in ("train", "val", "test")}
    convert(
        args.images.resolve(), splits, args.output.resolve(), args.task,
        args.category_id, args.train_limit, args.seed,
    )


if __name__ == "__main__":
    main()
