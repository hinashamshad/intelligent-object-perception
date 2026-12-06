"""Create the authorized Object-only training derivative and verify it without training."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

from scripts.audit_warehouse import read_image
from scripts.prepare_armbench_smoke import invalid_polygon
from scripts.prepare_warehouse import label_row
from scripts.train import valid_geometry

EXPECTED_SOURCE = {
    "train": "d1d195702aad5339198334e4598b1f7bd14aa682105f94e50cc23a3e6f0a1f72",
    "val": "eba017f4f923291e57d5ce8a124d3e915b341c94c1b85b4bc9c8ae9fcf1a6c75",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2)


def validation_inventory(root):
    with (root / "smoke_dataset_manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    expected = {row["derived_file"]: row["sha256"] for row in rows}
    actual = {file.relative_to(root).as_posix(): sha(file)
              for file in sorted((root / "images/val").glob("*.jpg"))}
    if actual != expected:
        raise ValueError("Validation image bytes or membership differ from the verified manifest")
    labels = {file.name: sha(file) for file in sorted((root / "labels/val").glob("*.txt"))}
    if {Path(name).stem for name in labels} != {Path(name).stem for name in actual}:
        raise ValueError("Validation image and label membership differ")
    return rows, labels


def plan(source, prior, approval):
    dataset = read(source / "train.json")
    if {r["id"]: r["name"] for r in dataset["categories"]}.get(2) != "Object":
        raise ValueError("Source category 2 is not Object")
    ids = {row["id"] for row in prior["records"]}
    if len(ids) != 128:
        raise ValueError("Expected exactly 128 reviewed training IDs")
    declared = Counter(image["id"] for image in dataset["images"])
    images = {image["id"]: image for image in dataset["images"] if image["id"] in ids}
    if images.keys() != ids or any(declared[i] != 1 for i in ids):
        raise ValueError("Missing or ambiguous training image ID")
    groups = defaultdict(list)
    for annotation in dataset["annotations"]:
        if annotation["category_id"] == 2 and annotation["image_id"] in ids:
            groups[annotation["image_id"]].append(annotation)
    originals = {a["id"]: a for group in groups.values() for a in group}
    if len(originals) != 1087 or sum(map(len, groups.values())) != len(originals):
        raise ValueError("Source target count or annotation ID uniqueness changed")
    drops = set()
    changes = []
    for row in approval["train"]:
        keep, drop = row["retain"], row["proposed_suppress"]
        a, b = originals[keep], originals[drop]
        if (keep >= drop or drop in drops or a["image_id"] != row["image_id"]
                or {k:v for k,v in a.items() if k != "id"} != {k:v for k,v in b.items() if k != "id"}):
            raise ValueError(f"Suppression no longer matches original records: {keep}, {drop}")
        drops.add(drop)
        changes.append({"image_id": a["image_id"], "image": images[a["image_id"]]["file_name"],
                        "retain_id": keep, "suppressed_id": drop, "original_records": [a, b],
                        "reason": "All native COCO fields except annotation ID are identical"})
    if len(drops) != 29 or any(row["retain_id"] in drops for row in changes):
        raise ValueError("Approved mapping has wrong count or would remove a retained target")
    return images, groups, drops, changes


def create(source, validation, prior, approval, output):
    if (output.exists() or output.is_relative_to(source) or output.is_relative_to(validation)
            or source.is_relative_to(output) or validation.is_relative_to(output)):
        raise ValueError("Output must be a new directory separate from all input datasets")
    official_before = {split: sha(source / f"{split}.json") for split in EXPECTED_SOURCE}
    if official_before != EXPECTED_SOURCE:
        raise ValueError("Original train/val JSON hashes no longer match the previous audit")
    val_rows, val_labels_before = validation_inventory(validation)
    validation_hashes = {row["sha256"] for row in val_rows}
    validation_names = {row["source_file"] for row in val_rows}
    images, groups, drops, changes = plan(source, prior, approval)
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("images/train", "labels/train"):
        (output / folder).mkdir(parents=True)
    native = []
    manifest = []
    seen = set()
    for record in sorted(prior["records"], key=lambda row: row["id"]):
        image_id = record["id"]
        info = images[image_id]
        filename = info["file_name"]
        image_root = (source / "images").resolve()
        path = (image_root / filename).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            raise ValueError(f"Missing or out-of-root file: {path}")
        pixels, data = read_image(path)
        w, h = info["width"], info["height"]
        digest = hashlib.sha256(data).hexdigest()
        if pixels is None or pixels.shape[:2] != (h, w) or digest != record["sha256"]:
            raise ValueError(f"Changed or invalid image: {filename}")
        if digest in seen or digest in validation_hashes or filename in validation_names:
            raise ValueError(f"Duplicate or validation overlap: {filename}")
        seen.add(digest)
        targets = [a for a in groups[image_id] if a["id"] not in drops]
        boxes = []
        for label in targets:
            box = label_row(label, w, h, "detect")
            if (label["image_id"] != image_id or label["category_id"] != 2
                    or label.get("iscrowd") or not valid_geometry(box, "detect")
                    or invalid_polygon(label, w, h)):
                raise ValueError(f"Invalid retained annotation: {label['id']}")
            boxes.append(box)
        if len({tuple(np.asarray(box, dtype=np.float32)) for box in boxes}) != len(boxes):
            raise ValueError(f"Repeated retained YOLO boxes: {filename}")
        relative = Path("images/train") / f"{image_id:06d}.jpg"
        with (output / relative).open("xb") as stream:
            stream.write(data)
        label_file = output / "labels/train" / f"{image_id:06d}.txt"
        with label_file.open("x", encoding="utf-8") as stream:
            stream.write("\n".join(" ".join(format(v, ".12g") for v in box) for box in boxes))
        readback = [tuple(map(float,line.split())) for line in label_file.read_text().splitlines()]
        if (sha(output / relative) != digest or len(readback) != len(boxes)
                or not np.allclose(readback, boxes, atol=1e-10, rtol=0)):
            raise ValueError(f"Derived write verification failed: {filename}")
        native.extend(targets)
        manifest.append({
            "source_image_id": image_id, "source_file": filename, "derived_file": relative.as_posix(),
            "sha256": digest, "before": len(groups[image_id]), "after": len(targets),
            "retained_ids": [a["id"] for a in targets],
        })
    if len(native) != 1058 or sum(row["before"] for row in manifest) != 1087:
        raise ValueError("Verified before/after counts do not match approval")
    write(output / "train_native_annotations.json", {
        "images": list(images.values()), "annotations": native, "categories": [{"id": 2, "name": "Object"}],
    })
    write(output / "manifest.json", manifest)
    write(output / "annotation_changes.json", changes)
    config = {"path": str(output), "train": "images/train", "val": str(validation / "images/val"),
              "names": {0: "Object"}}
    yaml_path = output / "data.yaml"
    with yaml_path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream)
    resolved = check_det_dataset(str(yaml_path), autodownload=False)
    if (Path(resolved["train"]).resolve() != output / "images/train"
            or Path(resolved["val"]).resolve() != validation / "images/val"
            or resolved.get("test") or resolved["names"] != {0: "Object"}):
        raise ValueError("Ultralytics did not resolve the intended split or class mapping")
    loader = YOLODataset(
        img_path=resolved["train"], data=resolved, task="detect", imgsz=320,
        batch_size=1, augment=False, cache=False,
    )
    if len(loader) != 128 or sum(len(row["cls"]) for row in loader.labels) != 1058:
        raise ValueError("YOLO loader disagrees with expected counts")
    # Exercise actual image/target decoding without a model, optimizer, or training call.
    first = loader[0]
    if first["img"].shape[-2:] != (320, 320):
        raise ValueError("Unexpected decoded training tensor size")
    _, val_labels_after = validation_inventory(validation)
    official_after = {split: sha(source / f"{split}.json") for split in EXPECTED_SOURCE}
    if (val_labels_before != val_labels_after or official_before != official_after
            or any(sha(source / "images" / row["source_file"]) != row["sha256"] for row in manifest)):
        raise ValueError("Read-only inputs changed during preparation")
    report = {
        "status": "passed", "train_images": len(loader), "train_annotations_before": 1087,
        "train_annotations_after": len(native), "approved_suppressions": len(changes),
        "retained_validation_images": len(val_rows),
        "validation_annotations_from_unchanged_manifest": sum(int(r["instances"]) for r in val_rows),
        "validation_labels_before_after_identical": True, "official_source_json_sha256": official_after,
        "training_source_images_before_after_identical": True,
        "validation_image_bytes_match_prior_manifest": True,
        "loaded_train_items": len(loader), "loaded_train_targets": sum(len(row["cls"]) for row in loader.labels),
        "test_opened": False, "scene_independence": "UNKNOWN",
    }
    write(output / "integrity_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "validation", "prior", "approval", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    create(args.source.resolve(), args.validation.resolve(), read(args.prior), read(args.approval),
           args.output.resolve())
