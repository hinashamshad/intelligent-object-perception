"""Compare pretrained box and mask models on paired COCO8-seg conditions."""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT


def prepare_condition(source, target, condition, split="val"):
    images = sorted(path for path in (source / "images" / split).glob("*")
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No {split} images in {source}")
    image_ids = {}
    (target / "images").mkdir(parents=True)
    (target / "labels").mkdir()
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable image: {image_path}")
        if image_path.stem in image_ids:
            raise ValueError(f"Duplicate image stem: {image_path.stem}")
        image_ids[image_path.stem] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        labels = (source / "labels" / split / f"{image_path.stem}.txt").read_text().splitlines()
        transformed = []
        for line in labels:
            class_id, *coordinates = line.split()
            polygon = np.asarray(coordinates, dtype=float).reshape(-1, 2)
            if len(polygon) < 3 or not np.all((polygon >= 0) & (polygon <= 1)):
                raise ValueError(f"Invalid polygon in {image_path.name}")
            if condition == "rotate180":
                polygon = 1 - polygon
            transformed.append(" ".join([class_id, *map(str, polygon.ravel())]))
        if condition == "dark":
            image = np.rint(image * 0.4).astype(np.uint8)
        elif condition == "rotate180":
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif condition == "center_bar":
            width = image.shape[1]
            image[:, int(0.45 * width):int(0.55 * width)] = 114
        if not cv2.imwrite(str(target / "images" / f"{image_path.stem}.png"), image):
            raise OSError(f"Could not save condition image for {image_path}")
        (target / "labels" / f"{image_path.stem}.txt").write_text("\n".join(transformed))
    return image_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/raw/coco8-seg"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics/paired_eval"))
    parser.add_argument("--checkpoint", action="append", help="Optional extra checkpoint path")
    parser.add_argument("--only-checkpoints", action="store_true")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="val", choices=("val", "test", "calibration"))
    args = parser.parse_args()
    checkpoints = [] if args.only_checkpoints else ["yolo26n.pt", "yolo26n-seg.pt"]
    checkpoints.extend(args.checkpoint or [])
    if not checkpoints:
        parser.error("--only-checkpoints requires at least one --checkpoint")
    names_file = args.data / "data.yaml"
    if not names_file.is_file():
        names_file = ROOT / "cfg/datasets/coco8-seg.yaml"
    names = yaml.safe_load(names_file.read_text(encoding="utf-8"))["names"]
    conditions = ("clean", "dark", "rotate180", "center_bar")
    rows = []
    predictions = []
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        for condition in conditions:
            target = scratch / condition
            image_ids = prepare_condition(args.data, target, condition, args.split)
            config = target / "data.yaml"
            config.write_text(yaml.safe_dump({
                "path": str(target), "train": "images", "val": "images", "names": names,
            }))
            for checkpoint in dict.fromkeys(checkpoints):
                model = YOLO(checkpoint)

                def collect(
                    validator, condition=condition, checkpoint=checkpoint, image_ids=image_ids
                ):
                    stats = validator.metrics.stats
                    image = validator.batch_i
                    stem = Path(validator.dataloader.dataset.im_files[image]).stem
                    for confidence, cls, match in zip(
                        stats["conf"][-1], stats["pred_cls"][-1], stats["tp"][-1], strict=True
                    ):
                        predictions.append({
                            "condition": condition, "checkpoint": checkpoint, "image_index": image,
                            "image_id": image_ids[stem],
                            "class_id": int(cls), "score": float(confidence),
                            "matched_box_iou50": int(match[0]),
                        })

                model.add_callback("on_val_batch_end", collect)
                metrics = model.val(
                    data=str(config), device=args.device, imgsz=args.image_size, batch=1, workers=0,
                    plots=False, verbose=False, project=str(scratch / "runs"),
                )
                for task, score in [("box", metrics.box), ("mask", getattr(metrics, "seg", None))]:
                    if score is None:
                        continue
                    precision, recall = float(score.mp), float(score.mr)
                    rows.append({
                        "condition": condition, "checkpoint": checkpoint, "target": task,
                        "image_size": args.image_size,
                        "precision": precision, "recall": recall,
                        "f1_from_macro_pr": 2 * precision * recall / (precision + recall)
                        if precision + recall else 0.0,
                        "map50": float(score.map50), "map50_95": float(score.map),
                        "inference_ms": metrics.speed["inference"],
                        "inference_only_fps": 1000 / metrics.speed["inference"],
                    })
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if predictions:
        with (args.output / "confidence.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
    for checkpoint, task in dict.fromkeys((row["checkpoint"], row["target"]) for row in rows):
        values = [row["map50_95"] for row in rows
                  if (row["checkpoint"], row["target"]) == (checkpoint, task)]
        path = Path(checkpoint)
        name = "/".join(path.parts[-4:-2]) if path.name == "best.pt" else path.stem
        plt.plot(conditions, values, marker="o", label=f"{name} {task}")
    plt.ylabel("mAP50–95")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output / "robustness.png", dpi=160)


if __name__ == "__main__":
    main()
