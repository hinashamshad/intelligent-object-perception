"""Verify and copy the approved train and validation inputs for the CPU pilot."""

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.data_quality.materialize_approved_pilot import sha, write


def main():
    train = Path("datasets/processed/armbench_object_pilot_train_v1").resolve()
    config = yaml.safe_load((train / "data.yaml").read_text())
    val = Path(config["val"]).parent.parent
    stage = Path("results/armbench_pilot_staging_v1").resolve()
    if config != {"path": str(train), "train": "images/train", "val": str(val / "images/val"),
                  "names": {0: "Object"}}:
        raise ValueError("Unexpected approved dataset configuration")
    train_rows = json.loads((train / "manifest.json").read_bytes())
    with (val / "smoke_dataset_manifest.csv").open(newline="", encoding="utf-8") as stream:
        val_rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    stage.mkdir()
    seen = set()
    filenames = set()
    inventory = []
    summary = {}
    for split, root, rows, expected in (
        ("train", train, train_rows, (128, 1058)),
        ("val", val, val_rows, (6650, 69343)),
    ):
        images = root / "images" / split
        labels = root / "labels" / split
        expected_names = {Path(row["derived_file"]).name for row in rows}
        if (len(expected_names) != len(rows)
                or {p.name for p in images.iterdir() if p.suffix.lower() == ".jpg"} != expected_names
                or {p.stem for p in labels.glob("*.txt")} != {Path(n).stem for n in expected_names}):
            raise ValueError(f"Image or annotation membership mismatch in {split}")
        for kind in ("images", "labels"):
            (stage / kind / split).mkdir(parents=True)
        count = duplicates = negatives = 0
        for row in rows:
            image = root / row["derived_file"]
            if image.parent != images:
                raise ValueError(f"Unexpected image path: {image}")
            label = labels / image.with_suffix(".txt").name
            digest = sha(image)
            if digest != row["sha256"] or digest in seen or row["source_file"] in filenames:
                raise ValueError(f"Changed or repeated image: {image}")
            seen.add(digest)
            filenames.add(row["source_file"])
            decoded = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None or min(decoded.shape[:2]) < 10:
                raise ValueError(f"Invalid JPEG: {image}")
            targets = [tuple(map(float, line.split())) for line in label.read_text().splitlines()]
            for target in targets:
                cls, x, y, w, h = target
                if (cls != 0 or not np.isfinite(target).all() or min(w, h) <= 0
                        or min(x-w/2, y-h/2) < -1e-9 or max(x+w/2, y+h/2) > 1+1e-9):
                    raise ValueError(f"Invalid YOLO target in {label}: {target}")
            if len(targets) != int(row["after"] if split == "train" else row["instances"]):
                raise ValueError(f"Annotation count mismatch: {label}")
            count += len(targets)
            duplicates += len(targets) - len({tuple(np.float32(t)) for t in targets})
            negatives += not targets
            label_sha = sha(label)
            for source, source_sha in ((image, digest), (label, label_sha)):
                destination = stage / source.relative_to(root)
                shutil.copyfile(source, destination)
                if sha(destination) != source_sha:
                    raise ValueError(f"Staging copy differs: {destination}")
            inventory.append({"split": split, "image": row["derived_file"],
                              "source_image_id": row["source_image_id"],
                              "source_file": row["source_file"], "image_sha256": digest,
                              "label_sha256": label_sha, "rows": len(targets)})
        if (len(rows), count) != expected or (split == "train" and duplicates):
            raise ValueError(f"Membership or annotation total mismatch in {split}")
        summary[split] = {"images": len(rows), "stored_rows": count,
                          "repeated_float32_rows": duplicates, "negative_images": negatives}
    data = {"path": str(stage), "train": "images/train", "val": "images/val",
            "names": {0: "Object"}}
    (stage / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    write(stage / "file_manifest.json", inventory)
    write(stage / "verification.json", {"status": "passed", "sources": [str(train), str(val)],
                                        "config": data, "splits": summary})


if __name__ == "__main__":
    main()
