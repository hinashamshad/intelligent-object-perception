"""Stream a local video through YOLO and write an annotated MP4."""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="yolo26n.pt")
    args = parser.parse_args()
    if args.output.exists() or args.source.resolve() == args.output.resolve():
        parser.error("Choose a new output path")
    model = YOLO(args.model)
    capture = cv2.VideoCapture(str(args.source))
    writer = None
    frames = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not fps > 0:
            raise ValueError("Input video could not be opened or has invalid FPS")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise OSError("Could not open MP4 writer")
            result, = model.predict(frame, device="cpu", verbose=False)
            writer.write(result.plot())
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No frames decoded")
    print(f"Wrote {frames} annotated frames to {args.output}")


if __name__ == "__main__":
    main()
