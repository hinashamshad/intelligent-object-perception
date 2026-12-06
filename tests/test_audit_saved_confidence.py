import pytest

from scripts.audit_saved_confidence import reliability, validate_membership


def test_reliability_counts_score_one_and_reports_weighted_error():
    result = reliability([0, .25, 1], [0, 1, 1])
    assert result["brier"] == pytest.approx(.1875)
    assert result["ece"] == pytest.approx(.25)
    assert [row["bin"] for row in result["bins"]] == [0, 2, 9]


def test_prediction_membership_rejects_repeated_and_missing_images():
    manifest = [{"image": "images/val/a.jpg"}, {"image": "images/val/b.jpg"}]
    validate_membership([{"image": "b.jpg"}, {"image": "a.jpg"}], manifest)
    with pytest.raises(ValueError, match="membership"):
        validate_membership([{"image": "a.jpg"}, {"image": "a.jpg"}], manifest)
