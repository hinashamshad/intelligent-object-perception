"""Inventory COCO instance annotation files in an extracted warehouse release."""

import argparse
import json
from pathlib import Path


def inspect(root):
    candidates = []
    for path in sorted(root.rglob("*.json")):
        try:
            with path.open(encoding="utf-8-sig") as stream:
                dataset = json.load(stream)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read annotation JSON: {path}") from error
        if not isinstance(dataset, dict) or not {"images", "annotations"} <= dataset.keys():
            continue
        images = dataset["images"]
        annotations = dataset["annotations"]
        if not isinstance(images, list) or not isinstance(annotations, list):
            continue
        formats = {"polygon": 0, "rle": 0, "missing_or_other": 0}
        crowds = 0
        for annotation in annotations:
            segmentation = annotation.get("segmentation")
            kind = "missing_or_other"
            if isinstance(segmentation, list) and segmentation:
                kind = "polygon"
            elif isinstance(segmentation, dict) and "counts" in segmentation:
                kind = "rle"
            formats[kind] += 1
            crowds += bool(annotation.get("iscrowd"))
        candidates.append({
            "annotation_file": path.relative_to(root).as_posix(),
            "images": len(images),
            "annotations": len(annotations),
            "crowds": crowds,
            "mask_formats": formats,
            "categories": dataset.get("categories", []),
            "sample_image_paths": [record.get("file_name") for record in images[:3]],
        })
    if not candidates:
        raise ValueError("No COCO instance annotation files found")
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("The extracted dataset directory does not exist")
    candidates = inspect(args.root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(candidates, stream, indent=2)
    print(f"Recorded {len(candidates)} annotation files in {args.report}")


if __name__ == "__main__":
    main()
