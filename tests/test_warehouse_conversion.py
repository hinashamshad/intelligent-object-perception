import json
import random

import pytest

from scripts.prepare_warehouse import convert


def test_object_filter_and_training_only_sampling(tmp_path):
    splits = {}
    ids = {"train": [1, 2, 3], "val": [4, 5], "test": [6, 7]}
    for split, image_ids in ids.items():
        images, annotations = [], []
        for image_id in image_ids:
            name = f"{image_id}.jpg"
            (tmp_path / name).write_bytes(bytes([image_id]))
            images.append({"id": image_id, "file_name": name, "width": 100, "height": 50})
            annotations.extend([
                {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 100, 50]},
                {"image_id": image_id, "category_id": 2, "bbox": [10, 10, 40, 20]},
            ])
        splits[split] = tmp_path / f"{split}.json"
        splits[split].write_text(json.dumps({
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "Tote"}, {"id": 2, "name": "Object"}],
        }))
    target = tmp_path / "converted_subset"
    convert(tmp_path, splits, target, "detect", category_id=2, train_limit=1, seed=0)
    selected, = random.Random(0).sample(ids["train"], 1)
    assert (target / "images/train/000000.jpg").read_bytes() == bytes([selected])
    for split, count in {"train": 1, "val": 2, "test": 2}.items():
        labels = sorted((target / "labels" / split).glob("*.txt"))
        assert len(labels) == count
        assert all(path.read_text() == "0 0.3 0.4 0.4 0.4" for path in labels)
    for split in ("val", "test"):
        assert [p.read_bytes() for p in sorted((target / "images" / split).glob("*.jpg"))] == [
            bytes([image_id]) for image_id in ids[split]
        ]


@pytest.mark.parametrize("task,expected", [
    ("detect", "0 0.3 0.4 0.4 0.4"),
    ("segment", "0 0.1 0.2 0.5 0.2 0.5 0.6"),
])
def test_preserves_splits_and_normalizes_labels(tmp_path, task, expected):
    splits = {}
    for index, split in enumerate(("train", "val", "test")):
        name = f"{split}.jpg"
        (tmp_path / name).write_bytes(bytes([index]))
        annotation = tmp_path / f"{split}.json"
        annotation.write_text(json.dumps({
            "images": [{"id": 1, "file_name": name, "width": 100, "height": 50}],
            "annotations": [{
                "image_id": 1, "bbox": [10, 10, 40, 20],
                "segmentation": [[10, 10, 50, 10, 50, 30]],
            }],
        }))
        splits[split] = annotation
    output = tmp_path / "converted"
    convert(tmp_path, splits, output, task)
    for split in splits:
        assert (output / "labels" / split / "000000.txt").read_text() == expected
    (tmp_path / "test.jpg").write_bytes(bytes([0]))
    with pytest.raises(ValueError, match="shared across splits"):
        convert(tmp_path, splits, tmp_path / "leak", task)
    assert not (tmp_path / "leak").exists()
