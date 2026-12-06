import hashlib
import io
import tarfile

import pytest

from scripts import download_armbench, extract_armbench


@pytest.mark.parametrize("unsafe", [False, True])
def test_extraction_inventory_and_path_boundary(tmp_path, monkeypatch, unsafe):
    archive = tmp_path / "fixture.tar.gz"
    output = tmp_path / "dataset"
    with tarfile.open(archive, "w:gz") as fixture:
        names = ["../escape.jpg"] if unsafe else ["subset/images/a.jpg", "subset/train.json"]
        for name in names:
            data = b"fixture"
            member = tarfile.TarInfo(name)
            member.size = len(data)
            fixture.addfile(member, io.BytesIO(data))
    monkeypatch.setattr(download_armbench, "SIZE", archive.stat().st_size)
    monkeypatch.setattr(
        download_armbench, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    if unsafe:
        with pytest.raises(ValueError, match="Invalid archive path"):
            extract_armbench.extract(archive, output)
        assert not output.exists()
    else:
        assert extract_armbench.extract(archive, output) == {".jpg": 1, ".json": 1}
        assert (output / "subset/images/a.jpg").read_bytes() == b"fixture"
