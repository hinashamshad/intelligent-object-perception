"""Run the Stage A object-detection baseline on one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.detection.ultralytics_detector import UltralyticsDetector, detections_to_dicts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Local image path or URL")
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics detection checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--output-dir", type=Path, default=Path("results/predictions/baseline"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detector = UltralyticsDetector(args.model, args.device)
    detections, raw_result, elapsed_seconds = detector.predict(
        args.source,
        confidence_threshold=args.confidence,
        image_size=args.image_size,
    )

    image_path = args.output_dir / "annotated.jpg"
    raw_result.save(filename=str(image_path))
    report = {
        "status": "demonstration_only",
        "source": args.source,
        "model": args.model,
        "device": args.device,
        "confidence_threshold": args.confidence,
        "image_size": args.image_size,
        "wall_time_seconds": elapsed_seconds,
        "detection_count": len(detections),
        "detections": detections_to_dicts(detections),
    }
    report_path = args.output_dir / "predictions.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved annotated image to {image_path}")
    print(f"Saved prediction records to {report_path}")


if __name__ == "__main__":
    main()

