"""Stack Overflow Developer Survey 2023-2026: one harmonised respondent-level table.

Every label is mapped explicitly. A label the maps do not know stops the build
with `UnmappedValueError` instead of silently becoming missing.
"""

from pathlib import Path

import pandas as pd

from trust_but_verify.mappings import load_countries

YEARS = (2023, 2024, 2025, 2026)
RAW_FILES: dict[int, str] = {year: f"so/{year}/results.csv" for year in YEARS}

_COMMON = {
    "ResponseId": "response_id",
    "Age": "age",
    "YearsCode": "years_code",
    "DevType": "role",
    "Country": "country",
    "AISelect": "ai_select",
    "AISent": "attitude",
}
# The trust question is AIBen in 2023 and AIAcc in 2024-2025 (the two names swapped
# between those years). 2026 asks a different trust question, so it has none here.
CORE_COLUMNS: dict[int, dict[str, str]] = {
    2023: {**_COMMON, "AIBen": "trust"},
    2024: {**_COMMON, "AIAcc": "trust"},
    2025: {**_COMMON, "AIAcc": "trust"},
    2026: {
        "ResponseId": "response_id",
        "Age": "age",
        "YearsCode": "years_code",
        "Role": "role",
        "Country": "country",
        "AISelect": "ai_select",
        "AISentiment": "attitude",
    },
}

AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
EXP_BANDS = ["0-4", "5-9", "10-19", "20+"]
ATTITUDES = [
    "very_favourable",
    "favourable",
    "neutral",
    "unfavourable",
    "very_unfavourable",
    "unsure",
]
TRUST_LEVELS = ["highly_trust", "somewhat_trust", "neutral", "somewhat_distrust", "highly_distrust"]

AGE_MAP: dict[str, str | None] = {
    "18-24 years old": "18-24",
    "25-34 years old": "25-34",
    "35-44 years old": "35-44",
    "45-54 years old": "45-54",
    "55-64 years old": "55-64",
    "65 years or older": "65+",
    "Under 18 years old": None,
    "Prefer not to say": None,
}
ATTITUDE_MAP: dict[str, str | None] = {
    "Very favorable": "very_favourable",
    "Favorable": "favourable",  # 2023-2025
    "Somewhat favorable": "favourable",  # 2026
    "Indifferent": "neutral",  # 2023-2025
    "Neutral": "neutral",  # 2026
    "Somewhat unfavorable": "unfavourable",  # 2026
    "Unfavorable": "unfavourable",  # 2023-2025
    "Very unfavorable": "very_unfavourable",
    "Unsure": "unsure",  # 2023-2025
    "Not sure": "unsure",  # 2026
}
TRUST_MAP: dict[str, str | None] = {
    "Highly trust": "highly_trust",
    "Somewhat trust": "somewhat_trust",
    "Neither trust nor distrust": "neutral",
    "Somewhat distrust": "somewhat_distrust",
    "Highly distrust": "highly_distrust",
}
# Every answer AISelect may hold; for 2026 (multi-select) every option.
AI_SELECT_LABELS: dict[int, frozenset[str]] = {
    2023: frozenset({"Yes", "No, but I plan to soon", "No, and I don't plan to"}),
    2024: frozenset({"Yes", "No, but I plan to soon", "No, and I don't plan to"}),
    2025: frozenset(
        {
            "Yes, I use AI tools daily",
            "Yes, I use AI tools weekly",
            "Yes, I use AI tools monthly or infrequently",
            "No, but I plan to soon",
            "No, and I don't plan to",
        }
    ),
    2026: frozenset(
        {
            "General-purpose AI chat tools",
            "AI coding assistants or coding agents",
            "AI agents or automated workflows",
            "Internal AI tools built by my company",
            "I don't use AI tools",
        }
    ),
}
NON_USER_2026 = "I don't use AI tools"

FAVOURABLE = {"very_favourable", "favourable"}
DISTRUST = {"somewhat_distrust", "highly_distrust"}


class UnmappedValueError(ValueError):
    def __init__(self, column: str, year: int, values: list[str]):
        super().__init__(f"{column} ({year}): unmapped values {values}")


def normalise_text(s: pd.Series) -> pd.Series:
    """Nullable string; strip spaces and turn a curly apostrophe into a straight one."""
    s = s.astype("string").str.strip().str.replace("\u2019", "'", regex=False)
    return s.mask((s == "").fillna(False))


def read_columns(path: Path, columns: dict[str, str]) -> pd.DataFrame:
    """Read only `columns` as text and rename them.

    The survey files write a missing answer as the literal `NA`, so `NA` and empty cells
    are missing; every other text (for example "None") is kept as it is.
    """
    df = pd.read_csv(
        path,
        usecols=list(columns),
        dtype=str,
        keep_default_na=False,
        na_values=["", "NA"],
        encoding="utf-8-sig",
    )
    df = df[list(columns)].rename(columns=columns)
    return df.apply(normalise_text)


def _check_known(values: pd.Series, known: frozenset[str] | dict, column: str, year: int) -> None:
    unmapped = sorted(set(values.dropna()) - set(known))
    if unmapped:
        raise UnmappedValueError(column, year, unmapped)


def map_strict(s: pd.Series, mapping: dict[str, str | None], column: str, year: int) -> pd.Series:
    """Map labels; NA stays NA, a label mapped to None becomes NA, an unknown label raises."""
    s = normalise_text(s)
    _check_known(s, mapping, column, year)
    return s.map(mapping).astype("string")


def parse_years_code(s: pd.Series) -> pd.Series:
    """Years of coding as float; anything but a known phrase or an integer 0-60 is NA."""
    s = normalise_text(s)
    phrases = s.map({"Less than 1 year": 0.5, "More than 50 years": 51.0}).astype("float64")
    integer = s.where(s.str.fullmatch(r"[0-9]+").fillna(False))
    numbers = pd.to_numeric(integer, errors="coerce").astype("float64")
    numbers = numbers.where(numbers.between(0, 60))
    return phrases.fillna(numbers)


def exp_band(years: pd.Series) -> pd.Series:
    return pd.cut(
        years,
        bins=[0, 5, 10, 20, float("inf")],
        right=False,
        labels=EXP_BANDS,
        ordered=True,
    )


def is_ai_user(select: pd.Series, year: int) -> pd.Series:
    """Current AI user; NA when AISelect was not answered.

    2023-2024: "Yes". 2025: any "Yes, ..." frequency. 2026 (multi-select): at least one kind
    of AI tool ticked, even next to "I don't use AI tools" - the survey itself showed those
    respondents the AI questions, so they belong to the population asked about AI.
    """
    s = normalise_text(select)
    if year in (2023, 2024):
        out = s == "Yes"
    elif year == 2025:
        out = s.str.startswith("Yes")
    elif year == 2026:
        tools = s.str.replace(NON_USER_2026, "", regex=False).str.replace(";", "", regex=False)
        out = tools.str.strip() != ""
    else:
        raise ValueError(f"no AI-user rule for {year}")
    return out.astype("boolean")


def _ordered(s: pd.Series, categories: list[str]) -> pd.Categorical:
    return pd.Categorical(s, categories=categories, ordered=True)


def _flag(values: pd.Categorical, positive: set[str]) -> pd.Series:
    """True for a positive answer, False for any other answer, NA when unanswered."""
    s = pd.Series(values)
    return s.isin(positive).astype("boolean").mask(s.isna())


def harmonise_core(raw: pd.DataFrame, year: int, countries: dict[str, str | None]) -> pd.DataFrame:
    raw = raw.reset_index(drop=True)
    select = normalise_text(raw["ai_select"])
    options = select.str.split(";").explode().str.strip() if year == 2026 else select
    _check_known(options, AI_SELECT_LABELS[year], "ai_select", year)

    years = parse_years_code(raw["years_code"])
    attitude = _ordered(map_strict(raw["attitude"], ATTITUDE_MAP, "attitude", year), ATTITUDES)
    if "trust" in raw:
        trust_labels = map_strict(raw["trust"], TRUST_MAP, "trust", year)
    else:
        trust_labels = pd.Series(pd.NA, index=raw.index, dtype="string")
    trust = _ordered(trust_labels, TRUST_LEVELS)

    return pd.DataFrame(
        {
            "year": pd.Series(year, index=raw.index, dtype="int16"),
            "response_id": raw["response_id"].astype("int32"),
            "age_band": _ordered(map_strict(raw["age"], AGE_MAP, "age", year), AGE_BANDS),
            "years_code": years,
            "exp_band": exp_band(years),
            "role": normalise_text(raw["role"]),
            "country": normalise_text(raw["country"]),
            "iso2": map_strict(raw["country"], countries, "country", year),
            "ai_user": is_ai_user(select, year),
            "attitude": attitude,
            "favourable": _flag(attitude, FAVOURABLE),
            "trust": trust,
            "distrust": _flag(trust, DISTRUST),
        }
    )


def build_core(raw_root: Path) -> pd.DataFrame:
    """All four survey years harmonised and stacked, one row per respondent."""
    countries = load_countries()
    frames = [
        harmonise_core(
            read_columns(raw_root / RAW_FILES[year], CORE_COLUMNS[year]), year, countries
        )
        for year in YEARS
    ]
    core = pd.concat(frames, ignore_index=True)
    return core.sort_values(["year", "response_id"], ignore_index=True)


# --- 2026 only -------------------------------------------------------------------------

# Order of AIImpact_1..7 and AISat_1..7 in the 2026 schema.
TASKS = [
    "design",
    "implementation",
    "review",
    "debugging_refactoring",
    "documentation",
    "architecture_exploration",
    "communication",
]
WIDE_2026: dict[str, str] = {
    "ResponseId": "response_id",
    "AITrust": "trust_2026",
    "AIAvoid": "avoid",
    **{f"AIImpact_{i}": f"impact_{task}" for i, task in enumerate(TASKS, start=1)},
    **{f"AISat_{i}": f"sat_{task}" for i, task in enumerate(TASKS, start=1)},
}
MULTI_2026: dict[str, str] = {
    "LanguagesHaveWorkedWith": "languages_worked",
    "LanguagesUsedAI": "languages_ai",
    "AIWorkNext": "verify_steps",
    "AICodeAgentHaveWorkedWith": "agents_used",
    "AICodeAgentWantToUseNext6Months": "agents_want",
    "AICodeAgentAdmired": "agents_admired",
}


def build_2026(raw_root: Path) -> pd.DataFrame:
    """2026 single-choice AI questions, one row per respondent, raw labels as categories."""
    wide = read_columns(raw_root / RAW_FILES[2026], WIDE_2026)
    wide = wide.astype({c: "category" for c in wide.columns if c != "response_id"})
    wide["response_id"] = wide["response_id"].astype("int32")
    return wide.sort_values("response_id", ignore_index=True)


def explode_multi(raw: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Long table of multi-select answers: one row per respondent, question and option."""
    frames = []
    for raw_column, question in columns.items():
        options = raw[raw_column].astype("string").str.split(";")
        long = pd.DataFrame({"response_id": raw["response_id"], "option": options})
        long = long.explode("option", ignore_index=True)
        long["option"] = normalise_text(long["option"])
        long = long.dropna(subset=["option"])
        long.insert(1, "question", question)
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def build_2026_multi(raw_root: Path) -> pd.DataFrame:
    raw = read_columns(
        raw_root / RAW_FILES[2026],
        {"ResponseId": "response_id", **{column: column for column in MULTI_2026}},
    )
    raw["response_id"] = raw["response_id"].astype("int32")
    multi = explode_multi(raw, MULTI_2026)
    multi["question"] = pd.Categorical(multi["question"], categories=list(MULTI_2026.values()))
    multi["option"] = multi["option"].astype("category")
    # A stable sort keeps each answer's options in the order the respondent's cell lists them.
    return multi.sort_values(["question", "response_id"], kind="stable", ignore_index=True)
