import pytest

from scripts.prepare_armbench_masks import polygon_row


def test_object_polygon_maps_to_foreground_class_zero():
    annotation = {"id": 7, "category_id": 2, "segmentation": [[0, 0, 100, 0, 100, 50]]}
    assert polygon_row(annotation, 100, 100) == "0 0 0 1 0 1 0.5"
    with pytest.raises(ValueError, match="Unsupported"):
        polygon_row(annotation | {"category_id": 1}, 100, 100)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        polygon_row(annotation, 99, 100)
