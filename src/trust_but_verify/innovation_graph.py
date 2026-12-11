"""GitHub Innovation Graph tables: activity by economy and world totals by quarter.

The `EU` row is an aggregate of member economies and is excluded everywhere.
Innovation Graph lists a language or topic for an economy-quarter only when it
has more than 100 pushers, so world totals of `num_pushers` are lower bounds.
"""

from pathlib import Path

import pandas as pd

EXCLUDED_ECONOMIES = frozenset({"EU"})
INT_COLUMNS = ("developers", "git_pushes", "num_pushers", "year", "quarter")


def read_ig_csv(path: Path) -> pd.DataFrame:
    """Read an Innovation Graph CSV; `iso2_code` stays a string, so Namibia stays `NA`."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for column in INT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("int64")
    return df


def _period(df: pd.DataFrame) -> pd.Series:
    return df["year"].astype(str) + "Q" + df["quarter"].astype(str)


def economy_quarter(developers: pd.DataFrame, git_pushes: pd.DataFrame) -> pd.DataFrame:
    """Developers and git pushes per economy and quarter, EU excluded."""
    keys = ["iso2_code", "year", "quarter"]
    df = developers.merge(git_pushes, on=keys, how="outer", validate="one_to_one")
    df = df[~df["iso2_code"].isin(EXCLUDED_ECONOMIES)].rename(columns={"iso2_code": "iso2"})
    df["period"] = _period(df)
    df = df.astype({"developers": "Int64", "git_pushes": "Int64"})
    columns = ["iso2", "year", "quarter", "period", "developers", "git_pushes"]
    return df.sort_values(["iso2", "period"])[columns].reset_index(drop=True)


def world_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Sum `num_pushers` across economies (EU excluded) by `keys` and quarter."""
    df = df[~df["iso2_code"].isin(EXCLUDED_ECONOMIES)]
    out = df.groupby([*keys, "year", "quarter"], as_index=False)["num_pushers"].sum()
    out["period"] = _period(out)
    out = out.sort_values([*keys, "year", "quarter"])
    return out[[*keys, "year", "quarter", "period", "num_pushers"]].reset_index(drop=True)


def build_innovation_graph(raw_root: Path) -> dict[str, pd.DataFrame]:
    ig = raw_root / "ig"
    return {
        "gh_economy_quarter": economy_quarter(
            read_ig_csv(ig / "developers.csv"), read_ig_csv(ig / "git_pushes.csv")
        ),
        "gh_language_world": world_by(
            read_ig_csv(ig / "languages.csv"), ["language", "language_type"]
        ),
        "gh_topic_world": world_by(read_ig_csv(ig / "topics.csv"), ["topic"]),
    }
