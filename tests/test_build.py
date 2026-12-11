"""End-to-end build on a tiny synthetic raw tree; needs no real data, so it runs in CI."""

import csv
from pathlib import Path

import pandas as pd

from trust_but_verify.build import TABLES, main
from trust_but_verify.survey import CORE_COLUMNS, MULTI_2026, WIDE_2026


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def survey_row(year: int, response_id: int, **answers: str) -> dict[str, str]:
    """One respondent with every column the build reads; unanswered questions are `NA`."""
    columns = list(CORE_COLUMNS[year])
    if year == 2026:
        columns += [c for c in [*WIDE_2026, *MULTI_2026] if c not in columns]
    row = dict.fromkeys(columns, "NA")
    row.update(ResponseId=str(response_id), Age="25-34 years old", YearsCode="12")
    row.update(DevType="Developer, back-end", Role="Developer, back-end", Country="Germany")
    row.update(answers)
    return {column: row[column] for column in columns}


def make_raw_tree(root: Path) -> None:
    so = root / "so"
    write_csv(
        so / "2023/results.csv",
        [
            survey_row(2023, 1, AISelect="Yes", AISent="Very favorable", AIBen="Highly distrust"),
            survey_row(2023, 2, AISelect="No, and I don't plan to", Country="Namibia"),
        ],
    )
    write_csv(
        so / "2024/results.csv",
        [survey_row(2024, 1, AISelect="Yes", AISent="Favorable", AIAcc="Somewhat trust")],
    )
    write_csv(
        so / "2025/results.csv",
        [survey_row(2025, 1, AISelect="Yes, I use AI tools weekly", AISent="Indifferent")],
    )
    write_csv(
        so / "2026/results.csv",
        [
            survey_row(
                2026,
                1,
                AISelect="General-purpose AI chat tools",
                AISentiment="Somewhat favorable",
                AITrust="I trust it when I can easily verify the output",
                LanguagesHaveWorkedWith="Python;SQL",
                LanguagesUsedAI="Python",
            ),
            survey_row(
                2026,
                2,
                AISelect="General-purpose AI chat tools;I don’t use AI tools",
                AISentiment="Very unfavorable",
            ),
            survey_row(2026, 3, AISelect="I don’t use AI tools"),
        ],
    )
    ig = root / "ig"
    write_csv(
        ig / "developers.csv",
        [
            {"developers": "10", "iso2_code": "DE", "year": "2025", "quarter": "2"},
            {"developers": "5", "iso2_code": "NA", "year": "2025", "quarter": "2"},
            {"developers": "99", "iso2_code": "EU", "year": "2025", "quarter": "2"},
        ],
    )
    write_csv(
        ig / "git_pushes.csv",
        [{"git_pushes": "100", "iso2_code": "DE", "year": "2025", "quarter": "2"}],
    )
    write_csv(
        ig / "languages.csv",
        [
            {
                "num_pushers": n,
                "language": "Python",
                "language_type": "programming",
                "iso2_code": code,
                "year": "2025",
                "quarter": "2",
            }
            for n, code in [("200", "DE"), ("150", "NA"), ("999", "EU")]
        ],
    )
    write_csv(
        ig / "topics.csv",
        [{"num_pushers": "120", "topic": "llm", "iso2_code": "DE", "year": "2025", "quarter": "2"}],
    )


def test_build_runs_end_to_end_on_synthetic_raw_files(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    make_raw_tree(raw)
    counts = main(raw, out, download=False)

    assert counts == {
        "survey_core": 7,
        "survey_2026": 3,
        "survey_2026_multi": 3,
        "gh_economy_quarter": 2,
        "gh_language_world": 1,
        "gh_topic_world": 1,
    }
    assert sorted(p.stem for p in out.glob("*.parquet")) == sorted(TABLES)

    core = pd.read_parquet(out / "survey_core.parquet").set_index(["year", "response_id"])
    assert core.loc[(2023, 1), "favourable"] == True  # noqa: E712
    assert core.loc[(2023, 1), "distrust"] == True  # noqa: E712
    assert core.loc[(2023, 2), "iso2"] == "NA"  # Namibia survives the Parquet round trip
    assert core.loc[2026, "ai_user"].tolist() == [True, True, False]

    economies = pd.read_parquet(out / "gh_economy_quarter.parquet")
    assert sorted(economies["iso2"]) == ["DE", "NA"]
    languages = pd.read_parquet(out / "gh_language_world.parquet")
    assert languages["num_pushers"].tolist() == [350]  # EU's 999 excluded
