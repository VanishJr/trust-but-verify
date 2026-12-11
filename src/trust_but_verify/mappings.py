"""Hand-checked mapping tables shipped with the package (`mapping_data/*.csv`)."""

from importlib import resources

import pandas as pd


def _load(file: str, value_column: str) -> dict[str, str | None]:
    """Read `survey_name,<value_column>`; an empty value means "no counterpart" (None)."""
    with (
        resources.files("trust_but_verify")
        .joinpath("mapping_data", file)
        .open(encoding="utf-8") as f
    ):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
    return {
        name: value or None for name, value in zip(df["survey_name"], df[value_column], strict=True)
    }


def load_countries() -> dict[str, str | None]:
    """Survey country name -> ISO 3166-1 alpha-2 code (`NA` is Namibia, not missing)."""
    return _load("countries.csv", "iso2")


def load_languages() -> dict[str, str | None]:
    """Survey language name -> GitHub (linguist) language name, None when there is none."""
    return _load("languages.csv", "github_name")
