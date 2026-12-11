import hashlib
import io

import pytest

from trust_but_verify.download import ChecksumError, fetch
from trust_but_verify.sources import IG_COMMIT, SO_COMMIT, SOURCES, Source


def make_source(payload: bytes) -> Source:
    return Source(
        name="t",
        url="https://example.invalid/t.csv",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        dest="t/t.csv",
    )


def files(root):
    return [p for p in root.rglob("*") if p.is_file()]


def test_fetch_writes_verified_file(tmp_path):
    path = fetch(make_source(b"a,b\n1,2\n"), tmp_path, opener=lambda url: io.BytesIO(b"a,b\n1,2\n"))
    assert path == tmp_path / "t/t.csv" and path.read_bytes() == b"a,b\n1,2\n"


def test_fetch_rejects_wrong_bytes_and_leaves_nothing(tmp_path):
    with pytest.raises(ChecksumError):
        fetch(make_source(b"good"), tmp_path, opener=lambda url: io.BytesIO(b"bad!"))
    assert files(tmp_path) == []


def test_fetch_rejects_lfs_pointer(tmp_path):
    pointer = (
        b"version https://git-lfs.github.com/spec/v1\noid sha256:"
        + b"0" * 64
        + b"\nsize 158626799\n"
    )
    with pytest.raises(ChecksumError):
        fetch(make_source(b"real content"), tmp_path, opener=lambda url: io.BytesIO(pointer))
    assert files(tmp_path) == []


def test_fetch_skips_download_when_file_is_valid(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/t.csv").write_bytes(b"ok")

    def opener(url):
        raise AssertionError("must not download")

    assert fetch(make_source(b"ok"), tmp_path, opener=opener).read_bytes() == b"ok"


def test_fetch_replaces_corrupt_existing_file(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/t.csv").write_bytes(b"truncated")
    path = fetch(make_source(b"complete"), tmp_path, opener=lambda url: io.BytesIO(b"complete"))
    assert path.read_bytes() == b"complete"


def test_sources_are_pinned_and_unique():
    assert len(SOURCES) == 12
    assert all(SO_COMMIT in s.url or IG_COMMIT in s.url for s in SOURCES)
    assert all(len(s.sha256) == 64 and s.size > 0 for s in SOURCES)
    assert len({s.dest for s in SOURCES}) == 12


class BreaksAfterFirstChunk:
    """A response that delivers some bytes and then fails, like a dropped connection."""

    def __init__(self, error: BaseException):
        self.error, self.calls = error, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        self.calls += 1
        if self.calls == 1:
            return b"partial"
        raise self.error


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), KeyboardInterrupt()])
def test_fetch_leaves_nothing_when_the_download_breaks(tmp_path, error):
    with pytest.raises(type(error)):
        fetch(
            make_source(b"complete file"), tmp_path, opener=lambda url: BreaksAfterFirstChunk(error)
        )
    assert files(tmp_path) == []


def test_fetch_replaces_file_with_right_size_but_wrong_hash(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/t.csv").write_bytes(b"abcd")
    path = fetch(make_source(b"wxyz"), tmp_path, opener=lambda url: io.BytesIO(b"wxyz"))
    assert path.read_bytes() == b"wxyz"


def test_fetch_never_keeps_an_invalid_file_when_offline(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/t.csv").write_bytes(b"truncated")

    def offline(url):
        raise OSError("network is unreachable")

    with pytest.raises(OSError):
        fetch(make_source(b"complete"), tmp_path, opener=offline)
    assert files(tmp_path) == []


def test_fetch_overwrites_a_stale_part_file(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/t.csv.part").write_bytes(b"left over from an earlier run")
    fetch(make_source(b"fresh"), tmp_path, opener=lambda url: io.BytesIO(b"fresh"))
    assert sorted(p.name for p in files(tmp_path)) == ["t.csv"]
