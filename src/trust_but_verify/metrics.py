"""Shared metrics for the notebook and the dashboard.

Base-population rule: the attitude and trust questions were shown to different groups
each year, so every cross-year attitude or trust figure is computed on current AI users
only, through `user_trend`.
"""

from typing import Literal

import pandas as pd

MIN_GROUP = 100
MIN_GROUP_LANGUAGE = 300


def share(df: pd.DataFrame, flag: str, by: list[str], min_n: int = MIN_GROUP) -> pd.DataFrame:
    """Share of True in `flag` among those who answered, per group of `by`.

    Returns `[*by, "n", "share"]`, where `n` counts non-missing answers. Groups with fewer
    than `min_n` answers are dropped. Rows follow the order of `by` (category order for
    categorical columns); rows with a missing group value are left out.
    """
    answered = df[df[flag].notna()]
    if by:
        grouped = answered.groupby(by, observed=True, sort=True)[flag]
        out = grouped.agg(n="count", share="mean").reset_index()
    else:
        n = len(answered)
        out = pd.DataFrame({"n": [n], "share": [answered[flag].mean() if n else float("nan")]})
    out = out[out["n"] >= min_n]
    return out.astype({"n": "int64", "share": "float64"}).reset_index(drop=True)


def ai_users(core: pd.DataFrame) -> pd.DataFrame:
    """Respondents who currently use AI tools (`ai_user` is True)."""
    return core[core["ai_user"].fillna(False).astype(bool)]


def use_share(core: pd.DataFrame, by: list[str], min_n: int = MIN_GROUP) -> pd.DataFrame:
    """Share of current AI users among everyone who answered the AI-use question."""
    return share(core, "ai_user", ["year", *by], min_n)


def user_trend(
    core: pd.DataFrame,
    flag: Literal["favourable", "distrust"],
    by: list[str],
    min_n: int = MIN_GROUP,
) -> pd.DataFrame:
    """Favourable or distrust share by year among current AI users only.

    This is the only cross-year entry point for attitude and trust.
    """
    if flag not in ("favourable", "distrust"):
        raise ValueError(f"user_trend is for 'favourable' or 'distrust', not {flag!r}")
    return share(ai_users(core), flag, ["year", *by], min_n)
