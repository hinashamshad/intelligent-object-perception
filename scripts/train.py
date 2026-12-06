"""Validate the local COCO8 sample and optionally run one CPU training epoch."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT


def valid_geometry(row, task):
    if task == "segment":
        coordinates = row[1:]
        if len(coordinates) < 6 or len(coordinates) % 2:
            return False
        polygon = np.array(coordinates, dtype=np.float32).reshape(-1, 2)
        return bool(np.all((polygon >= 0) & (polygon <= 1)) and cv2.contourArea(polygon) > 0)
    if len(row) != 5:
        return False
    _, x, y, w, h = row
    return (
        0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1
        and min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) >= -1e-5
    )


def inspect_dataset(root, names, task="detect"):
    seen = set()
    report = {}
    for split in ("train", "val"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        labels = {path.stem: path for path in (root / "labels" / split).glob("*.txt")}
        if not images or {path.stem for path in images} != labels.keys():
            raise ValueError(f"{split}: expected matching images and label files")
        records = []
        for image in images:
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            pixels = cv2.imread(str(image))
            if digest in seen or pixels is None:
                raise ValueError(f"Duplicate or unreadable image: {image}")
            seen.add(digest)
            rows = set()
            for line in labels[image.stem].read_text().splitlines():
                row = tuple(map(float, line.split()))
                if not row:
                    continue
                cls = row[0]
                if (
                    not all(map(math.isfinite, row))
                    or not cls.is_integer()
                    or int(cls) not in names
                    or not valid_geometry(row, task)
                    or row in rows
                ):
                    raise ValueError(f"Invalid or duplicate annotation in {image}: {line}")
                rows.add(row)
            records.append({
                "image": image.name, "sha256": digest, "height": pixels.shape[0],
                "width": pixels.shape[1], ("masks" if task == "segment" else "boxes"): len(rows),
            })
        report[split] = records
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--task", choices=("detect", "segment"), default="detect")
    args = parser.parse_args()
    dataset = "coco8-seg" if args.task == "segment" else "coco8"
    checkpoint = "yolo26n-seg.pt" if args.task == "segment" else "yolo26n.pt"
    root = Path("datasets/raw", dataset).resolve()
    config = yaml.safe_load((ROOT / f"cfg/datasets/{dataset}.yaml").read_text(encoding="utf-8"))
    report = inspect_dataset(root, config["names"], args.task)
    Path(f"results/metrics/{dataset}_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if args.inspect_only:
        return
    config.pop("download", None)
    config["path"] = str(root)
    with TemporaryDirectory() as temp:
        data = Path(temp) / "coco8-local.yaml"
        data.write_text(yaml.safe_dump(config), encoding="utf-8")
        YOLO(checkpoint).train(
            data=str(data), device="cpu", epochs=1, imgsz=320, batch=2, workers=0,
            seed=0, plots=False, project=str(Path("runs").resolve()), name=f"{dataset}_smoke",
        )


if __name__ == "__main__":
    main()
