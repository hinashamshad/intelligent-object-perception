import numpy as np
import torch
from ultralytics.data.utils import tile_windows
from ultralytics.utils.ops import merge_tiles


def payload(boxes, scores, classes):
    return {
        "bboxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "conf": torch.tensor(scores, dtype=torch.float32),
        "cls": torch.tensor(classes, dtype=torch.float32),
    }


def test_windows_cover_irregular_image_and_preserve_small_image():
    windows = tile_windows((91, 133), 48, .20)
    coverage = np.zeros((91, 133), dtype=bool)
    for x1, y1, x2, y2 in windows:
        coverage[y1:y2, x1:x2] = True
    assert coverage.all()
    assert len(windows) == len(set(windows))
    assert tile_windows((30, 41), 48, .20) == [(0, 0, 41, 30)]


def test_merge_restores_coordinates_and_separates_classes():
    windows = [(0, 0, 100, 100), (50, 0, 150, 100)]
    first = payload([[65, 20, 85, 45]], [.9], [0])
    second = payload([[15, 20, 35, 45], [15, 20, 35, 45], [60, 20, 80, 45]],
                     [.8, .7, .6], [0, 1, 0])
    result = merge_tiles([first, second], windows, (100, 150), .70, False, 300)
    assert result["bboxes"].tolist() == [[65, 20, 85, 45], [65, 20, 85, 45], [110, 20, 130, 45]]
    assert result["cls"].tolist() == [0, 1, 0]


def test_merge_keeps_uncovered_edge_detection_and_empty_tiles():
    windows = [(0, 0, 100, 100), (50, 0, 150, 100)]
    empty = payload([], [], [])
    clipped = payload([[76, 20, 100, 42]], [.8], [0])
    assert len(merge_tiles([empty, empty], windows, (100, 150), .70, False, 300)["bboxes"]) == 0
    assert merge_tiles([clipped, empty], windows, (100, 150), .70, False, 300)["bboxes"].tolist() == [
        [76, 20, 100, 42]
    ]
