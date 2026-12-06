"""Save an overlay and one full-resolution binary mask per predicted object."""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="yolo26n-seg.pt")
    parser.add_argument("--output", type=Path, default=Path("results/predictions/segmentation"))
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image file does not exist: {args.image}")

    model = YOLO(args.model)
    if model.task != "segment":
        parser.error("Expected an instance segmentation checkpoint")
    result, = model.predict(
        str(args.image), device="cpu", imgsz=640, conf=0.25, retina_masks=True, verbose=False,
    )
    count = len(result.boxes)
    masks = result.masks.data.cpu().numpy() if result.masks is not None else []
    if len(masks) != count:
        raise RuntimeError("Prediction boxes and instance masks are not aligned")

    args.output.mkdir(parents=True, exist_ok=False)
    instances = []
    for index, (box, mask) in enumerate(zip(result.boxes, masks, strict=True), start=1):
        if mask.shape != result.orig_shape:
            raise RuntimeError("Mask dimensions differ from the input image")
        filename = f"mask_{index:03d}.png"
        binary = (mask > 0).astype("uint8")
        if not cv2.imwrite(str(args.output / filename), binary * 255):
            raise OSError(f"Could not write {filename}")
        class_id = int(box.cls.item())
        instances.append({
            "class_id": class_id,
            "class_name": result.names[class_id],
            "confidence": box.conf.item(),
            "xyxy": box.xyxy[0].tolist(),
            "mask": filename,
            "mask_area_pixels": int(binary.sum()),
        })
    if not cv2.imwrite(str(args.output / "overlay.jpg"), result.plot()):
        raise OSError("Could not save the overlay")
    report = {"source": str(args.image), "model": args.model, "instances": instances}
    (args.output / "instances.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {count} instance masks and overlay to {args.output}")


if __name__ == "__main__":
    main()
