"""Ultralytics detection adapter with model-independent JSON output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    """One object prediction in pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


class UltralyticsDetector:
    """Thin detector wrapper that keeps vendor objects out of downstream modules."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.model_path = model_path
        self.device = device
        self.model = YOLO(model_path)

    def predict(
        self,
        source: str | Path | Image.Image,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
    ) -> tuple[list[Detection], Any, float]:
        """Predict one image and return normalized records, raw result, and wall time."""
        start = perf_counter()
        results = self.model.predict(
            source=str(source) if isinstance(source, (str, Path)) else source,
            conf=confidence_threshold,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )
        elapsed_seconds = perf_counter() - start
        if len(results) != 1:
            raise ValueError(f"Expected one image result, received {len(results)}")

        result = results[0]
        detections: list[Detection] = []
        if result.boxes is not None:
            for xyxy, confidence, class_id in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
                strict=True,
            ):
                class_index = int(class_id)
                detections.append(
                    Detection(
                        class_id=class_index,
                        class_name=str(result.names[class_index]),
                        confidence=float(confidence),
                        xyxy=tuple(float(value) for value in xyxy),
                    )
                )
        return detections, result, elapsed_seconds


def detections_to_dicts(detections: list[Detection]) -> list[dict[str, object]]:
    """Convert typed predictions into JSON-ready dictionaries."""
    return [asdict(detection) for detection in detections]

