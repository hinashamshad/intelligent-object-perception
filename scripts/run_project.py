"""Run the installed CPU pilot and collect its outputs in one directory."""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module, *arguments):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "datasets/raw/demo/bus.jpg")
    parser.add_argument("--video", type=Path, help="Optional local video to annotate")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    image = args.image.resolve()
    video = args.video.resolve() if args.video else None
    required = [image, ROOT / "yolo26n.pt", ROOT / "yolo26n-seg.pt"]
    required.extend(ROOT / "datasets/raw/coco8-seg" / name for name in ("images", "labels"))
    if video is not None:
        required.append(video)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        parser.error("Missing local assets: " + ", ".join(missing))
    output = args.output or ROOT / "results/predictions" / datetime.now().strftime(
        "project_%Y%m%d_%H%M%S_%f"
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("MPLBACKEND", "Agg")

    run("scripts.predict", image, "--output-dir", output / "detection")
    run("scripts.segment", image, "--output", output / "segmentation")
    run("scripts.evaluate", "--output", output / "evaluation")
    run("scripts.reliability", output / "evaluation/confidence.csv", output / "reliability")
    if video is not None:
        run("scripts.video", video, output / "annotated_video.mp4", "--model", "yolo26n-seg.pt")
    print(f"Project outputs: {output}")


if __name__ == "__main__":
    main()
