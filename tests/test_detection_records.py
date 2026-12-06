from src.detection.ultralytics_detector import Detection, detections_to_dicts


def test_detection_serialization_preserves_fields() -> None:
    detection = Detection(
        class_id=2,
        class_name="example",
        confidence=0.75,
        xyxy=(1.0, 2.0, 3.0, 4.0),
    )
    assert detections_to_dicts([detection]) == [
        {
            "class_id": 2,
            "class_name": "example",
            "confidence": 0.75,
            "xyxy": (1.0, 2.0, 3.0, 4.0),
        }
    ]

