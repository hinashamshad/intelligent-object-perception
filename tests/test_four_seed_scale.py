from scripts.summarize_four_seed_scale import aggregate


def test_aggregation_uses_within_seed_differences_and_excludes_undefined_pairs():
    rows = [
        {"seed": 0, "train_px": 320, "recall": .125, "small": None},
        {"seed": 0, "train_px": 480, "recall": .250, "small": .125},
        {"seed": 1, "train_px": 320, "recall": .500, "small": .250},
        {"seed": 1, "train_px": 480, "recall": .375, "small": .375},
        {"seed": 2, "train_px": 480, "recall": 1.000, "small": 1.000},
    ]

    seeds, metrics = aggregate(rows)

    assert seeds == [0, 1]
    assert metrics["recall"]["delta"]["values"] == [.125, -.125]
    assert metrics["recall"]["delta"]["mean"] == 0
    assert metrics["small"]["320"]["values"] == [.250]
    assert metrics["small"]["delta"]["values"] == [.125]
    assert metrics["small"]["delta"]["sd"] is None
