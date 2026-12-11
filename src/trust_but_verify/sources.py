"""Pinned source files: where each raw file comes from and what it must hash to."""

from dataclasses import dataclass

SO_COMMIT = "9dd5c163b7ec09ce5503f711c37a99dbd80ff3c7"
IG_COMMIT = "db6ccdf6a8938e10a4304447e3e302562fda3e64"

_SO_BASE = (
    f"https://media.githubusercontent.com/media/StackExchange/Survey/{SO_COMMIT}/packages/archive"
)
_IG_BASE = f"https://raw.githubusercontent.com/github/innovationgraph/{IG_COMMIT}/data"


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str
    size: int
    dest: str  # relative to the raw data root


def _so(year: int, kind: str, path: str, size: int, sha256: str) -> Source:
    return Source(
        name=f"so_{year}_{kind}",
        url=f"{_SO_BASE}/{path}",
        sha256=sha256,
        size=size,
        dest=f"so/{year}/{kind}.csv",
    )


def _ig(file: str, size: int, sha256: str) -> Source:
    return Source(
        name=f"ig_{file.removesuffix('.csv')}",
        url=f"{_IG_BASE}/{file}",
        sha256=sha256,
        size=size,
        dest=f"ig/{file}",
    )


SOURCES: tuple[Source, ...] = (
    _so(
        2023,
        "results",
        "2023/results.csv",
        158626799,
        "828874a3cf0fa1bbb4c3da6a87e5822b8563bbc04b21f9869479480dbcff410c",
    ),
    _so(
        2023,
        "schema",
        "2023/schema.csv",
        16442,
        "43ceb5126b9622bd863b366093c5373c1c0a0e65a3b8f640947b70524c94c1ec",
    ),
    _so(
        2024,
        "results",
        "2024/results.csv",
        159525875,
        "7f2c2dbf6989d00b80a7351de4bb3af4b52b21cc52d5c947891bbc4f4e5cbe49",
    ),
    _so(
        2024,
        "schema",
        "2024/schema.csv",
        12503,
        "d9c03fd43949dd9b0fea4847894c4011a6fe3c4390d5d8c48e078a8bfe623833",
    ),
    _so(
        2025,
        "results",
        "2025/results.csv",
        140893245,
        "2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa",
    ),
    _so(
        2025,
        "schema",
        "2025/schema.csv",
        30403,
        "1d24951e04eab46c6f9fecef6ce8e6b32a0a14a3f0eecdcf62f70833a74b3ff8",
    ),
    _so(
        2026,
        "results",
        "2026/survey_results_public.csv",
        122407316,
        "ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c",
    ),
    _so(
        2026,
        "schema",
        "2026/survey_results_schema.csv",
        93937,
        "0892967cacdac5cdd1a7668de6f5edd8947bcc0ab204b7ec3e2d81084eb00b63",
    ),
    _ig(
        "developers.csv", 94064, "395af35bf695a783fedf8618e5e6ac84c10956193271251ef6db26054ecb953f"
    ),
    _ig(
        "git_pushes.csv", 75668, "adbb384b124602788c24949f4ffc3ea6fd68cf35014f8d1c9dbe47b2abab39a5"
    ),
    _ig(
        "languages.csv", 6154689, "72932bc0f65f469f2f53a1b020d07bbd27cd1df6917809143ae6171e1b3aecaa"
    ),
    _ig("topics.csv", 2073756, "861d5e5640ea210ce413f5b98ea826882a81b7c7641ac4f7e91e2df2c2104446"),
)
