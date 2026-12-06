"""Export approved ARMBench training polygons as Object-only YOLO masks."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

from PIL import Image


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def polygon_row(annotation, width, height):
    polygons = annotation["segmentation"]
    if annotation["category_id"] != 2 or annotation.get("iscrowd") or len(polygons) != 1:
        raise ValueError(f"Unsupported instance {annotation['id']}")
    points = polygons[0]
    if len(points) < 6 or len(points) % 2:
        raise ValueError(f"Malformed polygon {annotation['id']}")
    normalized = [value / (width if index % 2 == 0 else height) for index, value in enumerate(points)]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in normalized):
        raise ValueError(f"Out-of-bounds polygon {annotation['id']}")
    return "0 " + " ".join(format(value, ".12g") for value in normalized)


def prepare(source, output):
    native = source / "train_native_annotations.json"
    data = json.loads(native.read_bytes())
    manifest = json.loads((source / "manifest.json").read_bytes())
    by_id = {image["id"]: image for image in data["images"]}
    annotations = defaultdict(dict)
    for annotation in data["annotations"]:
        image_id, annotation_id = annotation["image_id"], annotation["id"]
        if image_id not in by_id or annotation_id in annotations[image_id]:
            raise ValueError("Unknown image or duplicate instance ID")
        annotations[image_id][annotation_id] = annotation
    if len(by_id) != len(data["images"]) or {row["source_image_id"] for row in manifest} != by_id.keys():
        raise ValueError("Native images and approved manifest differ")
    prepared = []
    for row in manifest:
        image_id = row["source_image_id"]
        image = by_id[image_id]
        path = Path(row["derived_file"])
        if path.parent != Path("images/train") or digest(source / path) != row["sha256"]:
            raise ValueError(f"Unexpected image or digest: {path}")
        with Image.open(source / path) as decoded:
            if decoded.size != (image["width"], image["height"]):
                raise ValueError(f"Image dimensions differ: {path}")
        selected = row["retained_ids"]
        if set(selected) != annotations[image_id].keys() or len(selected) != len(set(selected)):
            raise ValueError(f"Approved instances differ: {path}")
        lines = [polygon_row(annotations[image_id][key], image["width"], image["height"]) for key in selected]
        prepared.append((row, path, lines))

    (output / "images/train").mkdir(parents=True, exist_ok=False)
    (output / "labels/train").mkdir(parents=True)
    records = []
    for row, path, lines in prepared:
        label = output / "labels/train" / path.with_suffix(".txt").name
        shutil.copyfile(source / path, output / path)
        label.write_text("".join(line + "\n" for line in lines), encoding="utf8")
        records.append(row | {"mask_label_sha256": digest(label)})
    (output / "mask_manifest.json").write_text(json.dumps({
        "native_sha256": digest(native), "category_mapping": {"2": 0}, "split": "train",
        "official_test_used": False, "records": records,
    }, indent=2), encoding="utf8")
    print(f"Exported {sum(len(lines) for _, _, lines in prepared)} masks across {len(prepared)} training images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("datasets/processed/armbench_object_pilot_train_v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    prepare(args.source, args.output)
