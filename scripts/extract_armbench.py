"""Verify and extract the official ARMBench archive into a fresh directory."""

import argparse
import json
import shutil
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from scripts.download_armbench import verify_archive


def extract(archive, output):
    digest = verify_archive(archive)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    with TemporaryDirectory(dir=output.parent) as staging:
        dataset = Path(staging) / "dataset"
        dataset.mkdir()
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                relative = PurePosixPath(member.name)
                if (
                    relative.is_absolute() or ".." in relative.parts
                    or any(":" in part or "\\" in part for part in relative.parts)
                ):
                    raise ValueError(f"Invalid archive path: {member.name}")
                if member.isdir():
                    continue
                if not member.isfile() or not relative.parts:
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                target = dataset.joinpath(*relative.parts)
                if not target.resolve().is_relative_to(dataset.resolve()):
                    raise ValueError(f"Archive path escapes the destination: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                suffix = target.suffix.lower()
                report[suffix] = report.get(suffix, 0) + 1
        if not report.get(".json") or not (report.get(".jpg") or report.get(".jpeg")):
            raise ValueError("Expected image and label files in the release")
        (dataset / "archive_verification.json").write_text(json.dumps({
            "archive": str(archive.resolve()),
            "size_bytes": archive.stat().st_size,
            "sha256": digest,
            "expected_checksum_source": "Official Hugging Face ARMBench X-Linked-ETag",
            "verified_at": datetime.now(UTC).isoformat(),
            "integrity_status": "verified",
        }, indent=2), encoding="utf-8")
        (dataset / "archive_inventory.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        dataset.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(extract(args.archive, args.output))
