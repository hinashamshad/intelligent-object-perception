from scripts.check_environment import environment_report


def test_environment_report_has_expected_sections() -> None:
    report = environment_report()
    assert set(report) == {"python", "platform", "processor", "packages", "accelerator"}
    assert report["packages"]["torch"]
    assert isinstance(report["accelerator"]["cuda_available"], bool)

