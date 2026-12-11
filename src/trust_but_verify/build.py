"""Build the processed tables: download and verify the raw files, then write Parquet.

Run with `make data` (or `python -m trust_but_verify.build`).
"""

from pathlib import Path

from trust_but_verify.download import fetch_all
from trust_but_verify.innovation_graph import build_innovation_graph
from trust_but_verify.survey import build_2026, build_2026_multi, build_core

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"

TABLES = (
    "survey_core",
    "survey_2026",
    "survey_2026_multi",
    "gh_economy_quarter",
    "gh_language_world",
    "gh_topic_world",
)


def main(raw_root: Path = RAW, out: Path = PROCESSED, download: bool = True) -> dict[str, int]:
    """Write `<name>.parquet` for every table in TABLES and return the row counts."""
    if download:
        fetch_all(raw_root)
    tables = {
        "survey_core": build_core(raw_root),
        "survey_2026": build_2026(raw_root),
        "survey_2026_multi": build_2026_multi(raw_root),
        **build_innovation_graph(raw_root),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        tables[name].to_parquet(out / f"{name}.parquet", engine="pyarrow", index=False)
    return {name: len(tables[name]) for name in TABLES}


if __name__ == "__main__":
    for name, rows in main().items():
        print(f"{name:<20} {rows:>9,} rows")
