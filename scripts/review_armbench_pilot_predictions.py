"""Produce reproducible examples from the pilot's saved best checkpoint."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

from scripts.data_quality.materialize_approved_pilot import write


def main():
    run = Path("results/armbench_pilot_yolo26n_cpu_v1")
    stage = Path("results/armbench_pilot_staging_v1")
    if not json.loads((run / "resources.json").read_text())["completed"]:
        raise ValueError("The pilot did not complete")
    output = run / "prediction_review"
    output.mkdir()
    images = sorted((stage / "images/val").glob("*.jpg"))[::277]
    model = YOLO(str(run / "train/weights/best.pt"))
    cases = []
    shown = {"matched": 0, "false_positive": 0, "missed": 0}
    for image in images:
        pred = model.predict(str(image.resolve()), device="cpu", imgsz=320,
                             conf=0.25, verbose=False)[0]
        height, width = pred.orig_shape
        rows = np.array([list(map(float, row.split()))[1:] for row in
                         (stage / "labels/val" / image.with_suffix(".txt").name).read_text().splitlines()],
                        dtype=np.float32).reshape(-1, 4)
        rows = np.unique(rows, axis=0)
        targets = np.column_stack((rows[:, :2] - rows[:, 2:]/2,
                                   rows[:, :2] + rows[:, 2:]/2)) * [width, height, width, height]
        scores = box_iou(pred.boxes.xyxy.cpu(), torch.tensor(targets, dtype=torch.float32)).numpy()
        remaining = set(range(len(targets)))
        matches = set()
        confidence = pred.boxes.conf.cpu().numpy()
        for idx in np.argsort(-confidence):
            if remaining:
                best = max(sorted(remaining), key=lambda target: scores[idx, target])
                if scores[idx, best] >= 0.5:
                    remaining.remove(best)
                    matches.add(idx)
        totals = {"matched": len(matches), "false_positive": len(confidence)-len(matches),
                  "missed": len(remaining)}
        selected = [key for key, count in totals.items() if count and shown[key] < 3]
        if selected:
            canvas = pred.orig_img.copy()
            for idx, box in enumerate(targets):
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 165, 0) if idx in remaining else (255, 255, 0), 4)
            for idx, box in enumerate(pred.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0) if idx in matches else (0, 0, 255), 5)
            legend = "Cyan: label | Green: match | Red: false positive | Blue: miss"
            scale = min(1.1, (width - 50) / cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0])
            cv2.putText(canvas, legend, (25, 55), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
            cv2.imencode(".jpg", canvas)[1].tofile(output / image.name)
            for key in selected:
                shown[key] += 1
        cases.append({"image": image.name, "saved": bool(selected), **totals})
    write(output / "cases.json", {"confidence": 0.25, "matching_iou": 0.5,
                                  "sample_stride": 277, "cases": cases})


if __name__ == "__main__":
    main()
