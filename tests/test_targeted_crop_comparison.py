import numpy as np
import torch

from scripts.targeted_crop_comparison import merge_predictions, offset_boxes, select_crop


def test_select_crop_is_deterministic_and_edge_aligned():
    boxes = np.array([[0, 0, 10, 10], [950, 750, 985, 785], [400, 300, 800, 650]])
    scores = np.array([.17, .20, .23])
    assert select_crop(boxes, scores, 800, 1000) == (616, 416, 1000, 800)
    assert select_crop(boxes, np.array([.01, .25, .4]), 800, 1000) is None
    assert select_crop(boxes[:1], scores[:1], 200, 300) == (0, 0, 300, 200)


def test_crop_projection_clips_to_source_window():
    assert offset_boxes(torch.tensor([[-2., 4., 30., 40.]]), (10, 20, 32, 50)).tolist() == [
        [10, 24, 32, 50]
    ]


def test_merge_suppresses_same_class_and_keeps_other_classes():
    def candidates(scores, classes):
        return {"bboxes": torch.tensor([[5., 10., 25., 30.]] * len(scores)).reshape(-1, 4),
                "conf": torch.tensor(scores), "cls": torch.tensor(classes)}

    result = merge_predictions(candidates([.9], [0]), candidates([.8, .7], [0, 1]))
    assert result["cls"].tolist() == [0, 1]
    assert len(merge_predictions(candidates([], []), candidates([], []))["conf"]) == 0
