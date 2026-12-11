import pandas as pd
import pytest

from trust_but_verify.innovation_graph import (
    build_innovation_graph,
    economy_quarter,
    read_ig_csv,
    world_by,
)


def test_world_sum_excludes_eu():
    df = pd.DataFrame(
        {
            "num_pushers": [100, 200, 999],
            "topic": ["llm"] * 3,
            "iso2_code": ["US", "DE", "EU"],
            "year": [2026] * 3,
            "quarter": [2] * 3,
        }
    )
    out = world_by(df, ["topic"])
    assert out.to_dict("records") == [
        {"topic": "llm", "year": 2026, "quarter": 2, "period": "2026Q2", "num_pushers": 300}
    ]


def test_economy_quarter_drops_eu_and_keeps_namibia(tmp_path):
    (tmp_path / "d.csv").write_text("developers,iso2_code,year,quarter\n5,NA,2025,2\n9,EU,2025,2\n")
    (tmp_path / "g.csv").write_text(
        "git_pushes,iso2_code,year,quarter\n50,NA,2025,2\n90,EU,2025,2\n"
    )
    out = economy_quarter(read_ig_csv(tmp_path / "d.csv"), read_ig_csv(tmp_path / "g.csv"))
    assert out[["iso2", "period", "developers", "git_pushes"]].to_dict("records") == [
        {"iso2": "NA", "period": "2025Q2", "developers": 5, "git_pushes": 50}
    ]


def test_economy_quarter_keeps_economies_missing_from_one_file(tmp_path):
    (tmp_path / "d.csv").write_text("developers,iso2_code,year,quarter\n5,TV,2025,2\n")
    (tmp_path / "g.csv").write_text("git_pushes,iso2_code,year,quarter\n")
    out = economy_quarter(read_ig_csv(tmp_path / "d.csv"), read_ig_csv(tmp_path / "g.csv"))
    assert out.loc[0, "developers"] == 5 and pd.isna(out.loc[0, "git_pushes"])


@pytest.mark.raw
def test_real_tables_cover_26_quarters(raw_root):
    t = build_innovation_graph(raw_root)
    eq = t["gh_economy_quarter"]
    assert eq["period"].nunique() == 26
    assert eq["period"].min() == "2020Q1" and eq["period"].max() == "2026Q2"
    assert "EU" not in set(eq["iso2"])
