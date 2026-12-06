"""Run both warehouse models from extracted COCO-format official splits."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module, *arguments):
    subprocess.run([sys.executable, "-m", module, *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=320)
    args = parser.parse_args()
    images = args.images.resolve()
    splits = {split: getattr(args, split).resolve() for split in ("train", "val", "test")}
    if not images.is_dir() or not all(path.is_file() for path in splits.values()):
        parser.error("Provide the extracted image directory and three existing COCO JSON files")
    if len(set(splits.values())) != 3:
        parser.error("The train, validation and test annotation files must be distinct")
    if min(args.epochs, args.batch, args.image_size) <= 0:
        parser.error("Epochs, batch size and image size must be positive")
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    prepared = workspace / "polygons"
    # Ultralytics derives detection boxes from these same polygons.
    run(
        "scripts.prepare_warehouse", "--images", images,
        "--train", splits["train"], "--val", splits["val"], "--test", splits["test"],
        "--task", "segment", "--output", prepared,
    )
    checkpoints = []
    for task in ("detect", "segment"):
        output = workspace / task
        run(
            "scripts.train_dataset", prepared / "data.yaml", "--task", task,
            "--epochs", args.epochs, "--device", args.device, "--batch", args.batch,
            "--image-size", args.image_size, "--output", output,
        )
        checkpoints.extend(("--checkpoint", output / "train/weights/best.pt"))
    run(
        "scripts.evaluate", "--data", prepared, "--split", "test", "--only-checkpoints",
        *checkpoints, "--image-size", args.image_size, "--device", args.device,
        "--output", workspace / "robustness",
    )
    print(f"Warehouse report artifacts: {workspace}")


if __name__ == "__main__":
    main()
