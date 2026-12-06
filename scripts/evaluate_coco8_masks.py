"""Validate the existing COCO8-seg smoke checkpoint on four local COCO images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import yaml


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path("datasets/raw/coco8-seg")
    checkpoint = Path("runs/coco8-seg_smoke/weights/best.pt")
    archive = json.loads(Path("results/metrics/coco8-seg_audit.json").read_text())
    if not checkpoint.is_file():
        parser.error("Missing local COCO8-seg smoke checkpoint")
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO
    import ultralytics
    import torch

    model = YOLO(str(checkpoint))
    config = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/datasets/coco8-seg.yaml").read_text(encoding="utf8"))
    if model.task != "segment" or model.names != config["names"]:
        parser.error("Checkpoint and COCO polygon class IDs differ")
    out = args.output.resolve()
    out.mkdir(parents=True)
    manifest = []
    for split in ("train", "val"):
        for row in archive[split]:
            image = Path("images") / split / row["image"]
            label = Path("labels") / split / image.with_suffix(".txt").name
            if sha(source / image) != row["sha256"]:
                raise ValueError(f"Source image mismatch: {image}")
            entries = (source / label).read_text().splitlines()
            if len(entries) != row["masks"]:
                raise ValueError(f"Mask count mismatch: {label}")
            for entry in entries:
                category, *points = entry.split()
                if int(category) not in model.names or len(points) < 6 or len(points) % 2:
                    raise ValueError(f"Invalid polygon: {label}")
                if not all(0 <= float(coordinate) <= 1 for coordinate in points):
                    raise ValueError(f"Polygon coordinate outside image: {label}")
            for path in (image, label):
                (out / "inputs" / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / path, out / "inputs" / path)
            manifest.append(row | {"split": split, "label_sha256": sha(source / label)})
    config.pop("download", None)
    config["path"] = str(out / "inputs")
    config_path = out / "data.yaml"
    config_path.write_text(yaml.safe_dump(config))
    settings = dict(split="val", imgsz=320, device="cpu", batch=2, workers=0, seed=0,
                    conf=.001, iou=.7, plots=True, project=str(out), name="validation")
    torch.set_num_threads(4)
    start = perf_counter()
    metrics = model.val(data=str(config_path), **settings)
    report = {"experiment_id": out.name, "dataset": "COCO8-seg", "status": "smoke_only",
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
              "settings": settings, "manifest": manifest, "results": metrics.results_dict,
              "speed_ms_per_image": metrics.speed, "wall_seconds": perf_counter() - start,
              "torch": str(torch.__version__), "ultralytics": ultralytics.__version__}
    with (out / "metrics.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
