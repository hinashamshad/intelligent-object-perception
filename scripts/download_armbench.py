"""Resume the official ARMBench segmentation archive with bounded range requests."""

import argparse
import hashlib
import time
from pathlib import Path

import requests

URL = (
    "https://huggingface.co/datasets/amazon/armbench-segmentation/"
    "resolve/main/archive/armbench-segmentation-0.1.tar.gz"
)
SIZE = 19_814_367_023
SHA256 = "ba09e89c7967ad42213b0077b0da1a2267d96ba1943dc439116b23a107b80b41"
CHUNK = 32 * 1024 * 1024


def verify_archive(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Archive length does not match the published release")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("Archive SHA-256 does not match the publisher's linked ETag")
    return digest


def download(directory, url=URL):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "armbench-segmentation-0.1.tar.gz"
    partial = archive.with_suffix(".gz.partial")
    if archive.exists():
        verify_archive(archive)
        return archive
    retries = 0
    with requests.Session() as session, partial.open("ab") as stream:
        offset = stream.tell()
        if offset > SIZE:
            raise ValueError("Partial file is larger than the official archive")
        while offset < SIZE:
            end = min(offset + CHUNK, SIZE) - 1
            try:
                with session.get(
                    url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                    stream=True, timeout=(15, 25),
                ) as response:
                    response.raise_for_status()
                    expected = f"bytes {offset}-{end}/{SIZE}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected server range: {response.headers.get('Content-Range')}")
                    for block in response.iter_content(256 * 1024):
                        if offset + len(block) > end + 1:
                            raise ValueError("Server exceeded the requested range")
                        stream.write(block)
                        offset += len(block)
                    if offset != end + 1:
                        raise requests.ConnectionError("Incomplete range")
                retries = 0
                print(f"{offset:,} / {SIZE:,} bytes", flush=True)
            except requests.RequestException as error:
                retries += 1
                if retries >= 5:
                    raise RuntimeError(
                        f"ARMBench transfer stopped at byte {offset} ({type(error).__name__})"
                    ) from None
                print(f"Retrying at byte {offset}: {type(error).__name__}", flush=True)
                time.sleep(retries * 2)
            finally:
                stream.flush()
    verify_archive(partial)
    partial.rename(archive)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mirror", action="store_true", help="Use the DaoCloud Hugging Face mirror")
    args = parser.parse_args()
    endpoint = URL.replace("huggingface.co", "hf.m.daocloud.io", 1) if args.mirror else URL
    print(download(args.directory, endpoint))
