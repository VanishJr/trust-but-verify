"""Download the pinned raw files and verify each one by size and SHA-256.

A file is written under its final name only after it has been verified, so an
interrupted download or a Git LFS pointer never ends up looking like real data.
"""

import hashlib
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from trust_but_verify.sources import SOURCES, Source

CHUNK = 1024 * 1024
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"


class ChecksumError(Exception):
    """A downloaded or existing file does not match its pinned size and hash."""

    def __init__(self, name: str, expected: str, got: str):
        super().__init__(f"{name}: expected {expected}, got {got}")
        self.name, self.expected, self.got = name, expected, got


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, source: Source) -> bool:
    """True if `path` exists with the pinned size and SHA-256 (size is checked first)."""
    if not path.is_file() or path.stat().st_size != source.size:
        return False
    return _sha256(path) == source.sha256


def _urlopen(url: str) -> BinaryIO:
    return urllib.request.urlopen(url, timeout=60)


def fetch(source: Source, root: Path, opener: Callable[[str], BinaryIO] = _urlopen) -> Path:
    """Return the verified file for `source` under `root`, downloading it if needed."""
    dest = root / source.dest
    if verify(dest, source):
        return dest
    dest.unlink(missing_ok=True)  # an invalid copy is never reused
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        with opener(source.url) as response, part.open("wb") as out:
            while chunk := response.read(CHUNK):
                digest.update(chunk)
                size += len(chunk)
                out.write(chunk)
        if size != source.size:
            raise ChecksumError(source.name, f"{source.size} bytes", f"{size} bytes")
        if digest.hexdigest() != source.sha256:
            raise ChecksumError(
                source.name, f"sha256 {source.sha256}", f"sha256 {digest.hexdigest()}"
            )
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest


def fetch_all(root: Path = DEFAULT_ROOT) -> list[Path]:
    """Fetch every pinned source into `root`, printing one line per file."""
    paths = []
    for source in SOURCES:
        path = fetch(source, root)
        print(f"{source.name:<20} {source.size / 1e6:8.2f} MB  ok", flush=True)
        paths.append(path)
    return paths


if __name__ == "__main__":
    fetch_all()
