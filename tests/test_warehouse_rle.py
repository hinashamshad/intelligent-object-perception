import pytest

from scripts.audit_warehouse import validate_rle


@pytest.mark.parametrize("counts", [[1, 2, 1, 2], "1210"])
def test_decode_coco_rle(counts):
    assert validate_rle({"size": [2, 3], "counts": counts}, 2, 3) == [1, 2, 1, 2]


@pytest.mark.parametrize("counts", [[6], [2, 5], "P"])
def test_reject_empty_or_invalid_rle(counts):
    with pytest.raises(ValueError):
        validate_rle({"size": [2, 3], "counts": counts}, 2, 3)
