"""Fine-tune a local YOLO dataset and evaluate its held-out splits."""

import argparse
import hashlib
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
import yaml
from ultralytics import YOLO


def train_with_resources(model, output, settings):
    """Record wall time and sampled peak resident memory while training."""
    stop = Event()
    process = psutil.Process()
    peak = process.memory_info().rss

    def sample_memory():
        nonlocal peak
        while not stop.wait(0.5):
            peak = max(peak, process.memory_info().rss)

    monitor = Thread(target=sample_memory, daemon=True)
    monitor.start()
    start = perf_counter()
    succeeded = False
    try:
        metrics = model.train(**settings)
        succeeded = True
        return metrics
    finally:
        stop.set()
        monitor.join()
        report = {
            "train_and_validation_wall_seconds": perf_counter() - start,
            "sampled_peak_process_rss_bytes": max(peak, process.memory_info().rss),
            "memory_sampling_seconds": 0.5,
            "training_call_succeeded": succeeded,
        }
        (output / "resources.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Local YOLO dataset YAML")
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--skip-test", action="store_true", help="Keep the official test set unopened")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.image_size, args.batch) < 1 or not args.lr0 > 0:
        parser.error("Epochs, image size, batch size and initial learning rate must be positive")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("No CUDA device is available in this Python environment")
    data = args.data.resolve()
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    required = ("train", "val") if args.skip_test else ("train", "val", "test")
    if "download" in config or not all(config.get(split) for split in required):
        parser.error(f"Supply a local dataset with explicit splits: {', '.join(required)}")
    root = Path(config.get("path") or data.parent)
    if not root.is_absolute():
        parser.error("Set path to the absolute dataset directory in the dataset YAML")
    split_paths = []
    seen_images = set()
    seen_hashes = set()
    for split in required:
        location = (root / config[split]).resolve()
        if not location.is_dir():
            parser.error(f"{split} must designate a local image directory")
        images = {
            image.resolve()
            for image in location.rglob("*")
            if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        if not images or images & seen_images:
            parser.error(f"{split} is empty or shares image paths with another split")
        digests = set()
        for image in images:
            with image.open("rb") as stream:
                digests.add(hashlib.file_digest(stream, "sha256").hexdigest())
        if digests & seen_hashes:
            parser.error(f"{split} contains byte-identical images from another split")
        seen_images |= images
        seen_hashes |= digests
        split_paths.append(str(location))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = "yolo26n-seg.pt" if args.task == "segment" else "yolo26n.pt"
    model = YOLO(checkpoint)
    settings = {"data": str(data), "imgsz": args.image_size, "device": args.device, "workers": 0}
    training = train_with_resources(model, output, settings | {
        "epochs": args.epochs, "batch": args.batch, "seed": 0,
        "project": str(output), "name": "train", "plots": args.plots,
        "optimizer": args.optimizer, "lr0": args.lr0,
    })
    best = output / "train" / "weights" / "best.pt"
    if args.skip_test:
        report = {
            "split_paths": split_paths,
            "checkpoint": str(best),
            "validation_metrics": {key: float(value) for key, value in training.results_dict.items()},
        }
        (output / "validation_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return
    metrics = YOLO(str(best)).val(
        **settings, split="test", batch=1, project=str(output), name="test", plots=False,
    )
    report = {
        "split_paths": split_paths,
        "checkpoint": str(best),
        "test_metrics": {key: float(value) for key, value in metrics.results_dict.items()},
    }
    (output / "held_out_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
