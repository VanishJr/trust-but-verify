"""Recompute every number a reader sees in the notebook and compare it with what is shown.

Works on the stored outputs of the executed notebook. The expected numbers are recomputed
here from the processed tables with plain pandas; this script does not import the project
package, so a bug there cannot hide itself.

Rules:
- A markdown or raw cell's numbers must equal the numbers registered under its tag, in the
  same order (no tag, or no entry: it must contain none). A raw cell is not run, but the HTML
  report shows it. Prose holds no HTML: the report would render it, and a form field or a
  comment could show or hide a number.
- The `setup` cell's printed numbers must equal its entry, in the same order.
- A `fig-*` cell's numbers (title, annotations, trace labels, heatmap cells, axis titles,
  colour bar title, hover text) must equal its entry, in any order. The entry lists the
  footnote's numbers (annotations on the figure as a whole) last, and those must be shown in
  the same order.
- A code comment contains no numbers except labels (years, question numbers, ranges, and the
  "Step 1" / "Step 2" headings of a figure cell): comments show in the notebook and the report.
- A number keeps its sign: a `-` or `−` directly before it, at the start or after a space,
  `(`, `[` or `=`, is part of it and shown as `-`. An `x` directly before a number, outside a
  word, is a times sign ("x9.9"), so the number is read.
- An `eda-*` cell's displayed table must equal its entry, cell by cell, as text.
- A code cell shows only what a rule above reads: `setup` one printed line, `eda-*` one table,
  `fig-*` one figure, any other code cell nothing. A figure output holds the figure and its PNG
  only, a table output its HTML and plain text: a static viewer could show any other copy.
- Every registered tag must exist in the notebook.

Usage: `make verify` (after `make notebook`).
"""

import html
import re
import sys
import tokenize
from collections import Counter
from io import StringIO

import nbformat
import pandas as pd

from notebook_io import PLOTLY_MIME, ROOT, figure, figure_texts, footnotes, load, table_html

Expected = dict[str, list[str] | pd.DataFrame]

_RANGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "25-64", "0-4", "5-9", "10-19"]
_OPEN_ENDED = ["65+", "20+"]

# Things that look like numbers but are labels, not data.
CONSTANTS = [
    r"(?<![\w.,#])202[0-6](?![\d%])",  # years, also in quarter labels ("2022Q4")
    r"\bQ(?:10|[1-9])\b",  # question numbers
    # a range label, also in the plural ("18–24s")
    *[rf"(?<![\w.,]){a}[-–]{b}s?(?![\w%])" for a, b in (r.split("-") for r in _RANGES)],
    *[rf"(?<![\w.,]){label[:-1]}\+" for label in _OPEN_ENDED],
    r"ODbL 1\.0",
    r"CC0 1\.0",
    r"16:9",
    r"100% stacked",  # a chart type
    r"ISO-3(?!\d)",  # Plotly's name for three-letter country codes
]
# An HTML tag; a "<" before a digit or a space is text ("<5%", "a < b").
_TAG = r"<[A-Za-z/!][^<>]*>"
_REMOVED_FIRST = [
    r"```.*?```",  # fenced code
    r"`[^`]*`",  # code spans
    r"\]\([^)]*\)",  # link targets
    r"https?://\S+",  # bare URLs
    _TAG,  # HTML tags
    r"%\{[^}]*\}",  # Plotly template placeholders, filled from the data on hover
]
# A sign belongs to the number when nothing but the start, a space, "(", "[" or "=" is
# before it: "−0.51" and "= -0.51" are negative, "82%-85%" and "- 29%" are not.
_NUMBER = re.compile(r"(?:(?<![^\s(\[=])[-−])?(?<![\w.#])\d+(?:,\d{3})*(?:\.\d+)?%?")


# An "x" used as a times sign: before a digit, not inside a word ("x9.9", not "0x1F").
_TIMES_X = re.compile(r"(?<![\w.])[xX](?=\d)")


def numbers(text: str) -> list[str]:
    """The data numbers in a text, in order; a minus sign is written `-`."""
    text = html.unescape(text)  # "&#53;&#48;%" shows as "50%"
    for pattern in [*_REMOVED_FIRST, *CONSTANTS]:
        text = re.sub(pattern, " ", text, flags=re.DOTALL)
    text = _TIMES_X.sub("×", text)
    return [number.replace("−", "-") for number in _NUMBER.findall(text)]


def _compare(name: str, found: list[str], want: list[str], ordered: bool = False) -> list[str]:
    """Problems when `found` and `want` differ as multisets, or (`ordered`) in order."""
    remaining = Counter(want)
    unverified = []
    for number in found:
        if remaining[number] > 0:
            remaining[number] -= 1
        else:
            unverified.append(number)
    missing = list(remaining.elements())
    problems = []
    if unverified:
        problems.append(f"{name}: unverified numbers {unverified}")
    if missing:
        problems.append(f"{name}: expected numbers not shown {missing}")
    if ordered and not problems and found != want:
        problems.append(f"{name}: numbers in the wrong order: shown {found}, expected {want}")
    return problems


# What each kind of code cell may show; any other output is read by no check.
_SHOWS = {"setup": "stream", "eda-": "table", "fig-": "figure"}
# The formats a figure or table output may hold, and how to name them in a problem.
_FORMATS = {
    "figure": ({PLOTLY_MIME, "image/png"}, "the figure and its PNG"),
    "table": ({"text/html", "text/plain"}, "the table"),
}


def _kind(output: nbformat.NotebookNode) -> str:
    if output.output_type == "stream":
        return "stream"
    data = output.get("data", {})
    if PLOTLY_MIME in data:
        return "figure"
    if "text/html" in data:
        return "table"
    return output.output_type


def _unread_output(name: str, tag: str | None, cell: nbformat.NotebookNode) -> list[str]:
    """A problem when a code cell shows more, or something else, than its rule reads."""
    shows = next((k for prefix, k in _SHOWS.items() if (tag or "").startswith(prefix)), None)
    kinds = [_kind(output) for output in cell.get("outputs", [])]
    unread = [k for k in kinds if k != shows] + [shows] * max(kinds.count(shows) - 1, 0)
    if not unread:
        return []
    return [
        f"{name}: shows output that no check reads ({', '.join(unread)}); "
        "tag it setup, eda-* or fig-*, or remove the output"
    ]


def _unchecked_copies(name: str, cell: nbformat.NotebookNode) -> list[str]:
    """A problem when a figure or table output also holds a format that no check reads."""
    problems = []
    for output in cell.get("outputs", []):
        allowed, keep = _FORMATS.get(_kind(output), (None, ""))
        extra = sorted(set(output.get("data", {})) - allowed) if allowed else []
        if extra:
            problems.append(f"{name}: output holds unchecked copies {extra}; keep {keep} only")
    return problems


def _html_in_prose(name: str, source: str) -> list[str]:
    tags = re.findall(_TAG, source)
    return [f"{name}: HTML in prose {tags}; write it in markdown"] if tags else []


# The headings of a figure cell's two steps ("# Step 1: Plotly Express base chart"), labels.
_STEP_HEADING = re.compile(r"^#\s*Step \d:")


def _numbers_in_comments(name: str, source: str) -> list[str]:
    """A problem when a code comment quotes a number that is not a label."""
    tokens = tokenize.generate_tokens(StringIO(source).readline)
    comments = [token.string for token in tokens if token.type == tokenize.COMMENT]
    found = [n for comment in comments for n in numbers(_STEP_HEADING.sub("#", comment))]
    if not found:
        return []
    return [f"{name}: numbers in code comments {found}; a comment quotes no data"]


def _footnote_order(name: str, fig_footnotes: list[str], want: list[str]) -> list[str]:
    """A problem when the footnote's numbers are not the last ones registered, in order."""
    shown = [n for text in fig_footnotes for n in numbers(text)]
    expected = want[len(want) - len(shown) :] if shown else []
    if shown == expected:
        return []
    return [f"{name}: footnote numbers in the wrong order: shown {shown}, expected {expected}"]


def _read_table(html: str) -> pd.DataFrame:
    """A displayed table read back as text, exactly as the reader sees it."""
    options = {"thousands": None, "keep_default_na": False}
    width = len(pd.read_html(StringIO(html), **options)[0].columns)
    as_text = {column: str for column in range(width)}
    return pd.read_html(StringIO(html), converters=as_text, **options)[0]


def _compare_table(tag: str, html: str, want: pd.DataFrame) -> list[str]:
    shown, expected = _read_table(html), _read_table(want.to_html())
    if list(shown.columns) != list(expected.columns) or shown.shape != expected.shape:
        return [
            f"{tag}: table shape differs: shown {list(shown.columns)} x {len(shown)} rows, "
            f"expected {list(expected.columns)} x {len(expected)} rows"
        ]
    return [
        f"{tag}: table differs at {shown.iat[r, 0]!r} / {column!r}: "
        f"shown {shown.iat[r, c]!r}, expected {expected.iat[r, c]!r}"
        for r in range(len(shown))
        for c, column in enumerate(shown.columns)
        if shown.iat[r, c] != expected.iat[r, c]
    ]


def _review(nb: nbformat.NotebookNode, expected: Expected) -> tuple[list[str], dict[str, int]]:
    """Problems, and the count of verified numbers per cell that shows any."""
    problems: list[str] = []
    verified: dict[str, int] = {}
    present = set()
    for index, cell in enumerate(nb.cells):
        tags = cell.metadata.get("tags", [])
        tag = tags[0] if tags else None
        present.update(tags)
        name = tag or f"{cell.cell_type} cell {index}"
        want = expected.get(tag, []) if tag else []
        prose = cell.cell_type in ("markdown", "raw")
        if cell.cell_type == "code":
            problems += _unread_output(name, tag, cell)
            problems += _unchecked_copies(name, cell)
            problems += _numbers_in_comments(name, cell.source)
        if prose:
            problems += _html_in_prose(name, cell.source)

        if prose or (tag or "").startswith("fig-") or tag == "setup":
            if isinstance(want, pd.DataFrame):
                problems.append(f"{name}: a table is registered, but the cell shows text")
                continue
            fig = None
            if prose:
                found = numbers(cell.source)
            elif tag == "setup":
                streams = [o for o in cell.get("outputs", []) if o.output_type == "stream"]
                found = [n for output in streams for n in numbers(output.text)]
            else:
                try:
                    fig = figure(cell)
                except ValueError as error:
                    problems.append(str(error))
                    continue
                found = [n for text in figure_texts(fig) for n in numbers(text)]
            # Prose and printed lines are read in order; a figure's texts have no reading order,
            # except its footnote.
            cell_problems = _compare(name, found, want, ordered=fig is None)
            if fig is not None and not cell_problems:
                cell_problems = _footnote_order(name, footnotes(fig), want)
        elif (tag or "").startswith("eda-"):
            if not isinstance(want, pd.DataFrame):
                problems.append(f"{name}: no expected table registered")
                continue
            try:
                html = table_html(cell)
            except ValueError as error:
                problems.append(str(error))
                continue
            cell_problems = _compare_table(name, html, want)
            found = [n for value in _read_table(html).to_numpy().ravel() for n in numbers(value)]
        else:
            continue

        problems += cell_problems
        if found and not cell_problems:
            verified[name] = len(found)

    problems += [
        f"{tag}: registered, but no cell has this tag" for tag in expected if tag not in present
    ]
    return problems, verified


def check(nb: nbformat.NotebookNode, expected: Expected) -> list[str]:
    """Problems found in the notebook; empty when every shown number is verified."""
    return _review(nb, expected)[0]


# Parameters, not data. MIN_N is MIN_GROUP in the project package's metrics.py:
# the smallest group whose share is shown; MIN_N_LANGUAGE is MIN_GROUP_LANGUAGE there.
MIN_N = 100
MIN_N_LANGUAGE = 300
NOT_ASKED = "—"
QUESTIONS = ["attitude", "trust"]
FILLED_COLUMNS = ["age_band", "years_code", "role", "country", "ai_user", "attitude", "trust"]
GROUPS = {"current AI users": True, "not users": False, "skipped the AI-use question": None}


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _whole(value: float) -> str:
    return f"{value:.0%}"


def _members(d: pd.DataFrame, ai_user: bool | None) -> pd.DataFrame:
    """Respondents of one year by their answer to the AI-use question (None: skipped it)."""
    if ai_user is None:
        return d[d["ai_user"].isna()]
    return d[d["ai_user"].eq(ai_user).fillna(False).astype(bool)]


def _setup(core: pd.DataFrame) -> Expected:
    """The line the setup cell prints after loading the table."""
    return {"setup": [f"{len(core):,}", f"{core['year'].nunique()}"]}


def _eda(core: pd.DataFrame) -> Expected:
    """The five exploratory tables, recomputed year by year."""
    years = sorted(int(y) for y in core["year"].unique())
    by_year = {y: core[core["year"] == y] for y in years}
    trust_years = [y for y in years if by_year[y]["trust"].notna().any()]

    sample, filled, asked, base, composition = {}, {}, {}, {}, {}
    for y, d in by_year.items():
        ai = d["ai_user"].dropna().astype(bool)
        has_trust = d["trust"].notna().any()
        countries = (d["iso2"].value_counts() >= MIN_N).sum()
        sample[y] = {
            "Respondents": f"{len(d):,}",
            "Answered the AI-use question": _pct(len(ai) / len(d)),
            "Current AI users (of those who answered)": _pct(ai.sum() / len(ai)),
            "Answered the attitude question": _pct(d["attitude"].notna().sum() / len(d)),
            "Answered the trust question": (
                _pct(d["trust"].notna().sum() / len(d)) if has_trust else NOT_ASKED
            ),
            f"Countries with at least {MIN_N} respondents": f"{countries:,}",
        }
        filled[y] = {
            column: _pct(d[column].notna().mean()) if d[column].notna().any() else NOT_ASKED
            for column in FILLED_COLUMNS
        }
        asked[y] = {
            f"{question.capitalize()}: {label}": (
                _pct(_members(d, value)[question].notna().mean())
                if d[question].notna().any()
                else NOT_ASKED
            )
            for question in QUESTIONS
            for label, value in GROUPS.items()
        }
        experience = d["exp_band"].dropna().astype(str)
        age = d["age_band"].dropna().astype(str)
        composition[y] = {
            "Median years of coding": f"{d['years_code'].median():.0f}",
            **{
                f"Coding {band} years".replace("-", "–"): _pct((experience == band).mean())
                for band in core["exp_band"].cat.categories
            },
            **{
                f"Age {band}".replace("-", "–"): _pct((age == band).mean())
                for band in core["age_band"].cat.categories
            },
        }
    for y in trust_years:
        d = by_year[y]
        bases = {
            "Everyone who answered": d,
            "Current AI users": _members(d, True),
            "Not users": _members(d, False),
        }
        base[y] = {}
        for label, members in bases.items():
            answers = members["distrust"].dropna().astype(bool)
            base[y][label] = _pct(answers.mean()) if len(answers) >= MIN_N else NOT_ASKED

    return {
        "eda-sample": pd.DataFrame(sample),
        "eda-missing": pd.DataFrame(filled),
        "eda-asked": pd.DataFrame(asked),
        "eda-base": pd.DataFrame(base),
        "eda-composition": pd.DataFrame(composition),
    }


def _eda_readings(core: pd.DataFrame) -> Expected:
    """The numbers quoted in the readings under the exploratory tables, recomputed on their own."""
    years = sorted(int(y) for y in core["year"].unique())
    by_year = {y: core[core["year"] == y] for y in years}
    trust_years = [y for y in years if by_year[y]["trust"].notna().any()]
    first, second, last = years[0], years[1], years[-1]

    def filled(column: str, y: int) -> float:
        return by_year[y][column].notna().mean()

    def answered(question: str, ai_user: bool, y: int) -> float:
        return _members(by_year[y], ai_user)[question].notna().mean()

    def countries(y: int) -> int:
        return (by_year[y]["iso2"].value_counts() >= MIN_N).sum()

    def distrust(members: pd.DataFrame) -> float:
        return members["distrust"].dropna().astype(bool).mean()

    def band_share(column: str, band: str, y: int) -> float:
        bands = by_year[y][column].dropna().astype(str)
        return (bands == band).mean()

    def median_years(y: int) -> str:
        return f"{by_year[y]['years_code'].median():.0f}"

    most_experienced = core["exp_band"].cat.categories[-1]
    youngest = core["age_band"].cat.categories[0]
    return {
        "text-eda-sample": [
            f"{len(by_year[first]):,}",
            f"{len(by_year[last]):,}",
            _pct(filled("ai_user", first)),
            _pct(filled("ai_user", last)),
            _pct(filled("attitude", last)),
            _pct(min(filled("attitude", y) for y in years[:-1])),
            str(MIN_N),
            f"{countries(first):,}",
            f"{countries(last):,}",
        ],
        "text-eda-missing": [
            _pct(min(filled("age_band", y) for y in years)),
            _pct(min(filled("role", y) for y in years)),
            _pct(filled("country", first)),
            _pct(filled("country", last)),
            _pct(filled("years_code", first)),
            _pct(filled("years_code", last)),
        ],
        "text-eda-asked": [
            _pct(min(answered("attitude", True, y) for y in years)),
            _pct(min(answered("trust", True, y) for y in trust_years)),
            _pct(answered("attitude", False, first)),
            _pct(answered("attitude", False, second)),
        ],
        "text-eda-base": [
            _pct(distrust(by_year[trust_years[0]])),
            _pct(distrust(by_year[trust_years[-1]])),
            _pct(distrust(_members(by_year[trust_years[0]], True))),
            _pct(distrust(_members(by_year[trust_years[-1]], True))),
            _pct(distrust(_members(by_year[trust_years[-1]], False))),
            _pct(distrust(by_year[second])),
        ],
        "text-eda-composition": [
            median_years(first),
            median_years(last),
            _pct(band_share("exp_band", most_experienced, first)),
            _pct(band_share("exp_band", most_experienced, last)),
            _pct(band_share("age_band", youngest, first)),
            _pct(band_share("age_band", youngest, last)),
        ],
        "text-eda-rules": [str(MIN_N)],
    }


def _points(value: float) -> str:
    return f"{value:.0f}"


def _q1_values(core: pd.DataFrame) -> dict[str, float | int | str]:
    """Q1: share of current AI users among everyone who answered the AI-use question."""
    answered = core[core["ai_user"].notna()]
    groups = answered.groupby(["exp_band", "year"], observed=True)["ai_user"]
    use = groups.agg(n="count", share=lambda s: s.astype(bool).mean())
    use = use[use["n"] >= MIN_N]
    share = use["share"]
    bands = core["exp_band"].cat.categories
    novices, veterans = bands[0], bands[-1]
    years = sorted(int(y) for y in use.index.get_level_values("year").unique())
    first, before_last, last = years[0], years[-2], years[-1]
    final = share.xs(last, level="year")

    def answered_share(y: int) -> float:
        return core.loc[core["year"] == y, "ai_user"].notna().mean()

    def answered_in_band(band: str, y: int) -> float:
        members = core[(core["year"] == y) & (core["exp_band"] == band)]
        return members["ai_user"].notna().mean()

    def gap(y: int) -> float:
        """The gap between novices and veterans, in percentage points."""
        return (share[novices, y] - share[veterans, y]) * 100

    return {
        "novices first": share[novices, first],
        "novices before last": share[novices, before_last],
        "novices last": share[novices, last],
        "veterans first": share[veterans, first],
        "veterans last": share[veterans, last],
        **{f"first year, {band}": value for band, value in share.xs(first, level="year").items()},
        "last year, lowest": final.min(),
        "last year, highest": final.max(),
        "smallest n": int(use["n"].min()),
        "gap first": gap(first),
        "gap before last": gap(before_last),
        "answered first": answered_share(first),
        "answered last": answered_share(last),
        "novices answered last": answered_in_band(novices, last),
        "veterans answered last": answered_in_band(veterans, last),
    }


def _q1(core: pd.DataFrame) -> Expected:
    v = _q1_values(core)
    first_year = [value for key, value in v.items() if key.startswith("first year, ")]
    return {
        "fig-q1": [
            # title: veterans first and last year, novices last year
            _whole(v["veterans first"]),
            _whole(v["veterans last"]),
            _whole(v["novices last"]),
            # labels at the first year, one per band
            *(_whole(value) for value in first_year),
            # the range at the last year, then the smallest group in the footnote
            _whole(v["last year, lowest"]),
            _whole(v["last year, highest"]),
            f"{v['smallest n']:,}",
        ],
        "text-q1": [
            _whole(v["novices first"]),
            _whole(v["veterans first"]),
            # the gap in points while the question stayed the same
            _points(v["gap first"]),
            _points(v["gap before last"]),
            _whole(v["last year, lowest"]),
            _whole(v["last year, highest"]),
            _pct(v["answered last"]),
            _pct(v["answered first"]),
            # the last step came with the 2026 question, which fewer novices answered
            _points(v["gap before last"]),
            _pct(v["novices answered last"]),
            _pct(v["veterans answered last"]),
            _whole(v["novices before last"]),
            _whole(v["novices last"]),
        ],
    }


def _q2_values(core: pd.DataFrame) -> dict[str, float | int | str]:
    """Q2: favourable share among current AI users who answered the attitude question."""
    users = core[core["ai_user"].fillna(False).astype(bool)]
    answered = users[users["favourable"].notna()]
    groups = answered.groupby(["age_band", "year"], observed=True)["favourable"]
    favourable = groups.agg(n="count", share=lambda s: s.astype(bool).mean())
    favourable = favourable[favourable["n"] >= MIN_N]
    share = favourable["share"]
    bands = core["age_band"].cat.categories
    youngest, oldest = bands[0], bands[-1]
    years = sorted(int(y) for y in favourable.index.get_level_values("year").unique())
    first, before_last, last = years[0], years[-2], years[-1]
    start = share.xs(first, level="year")
    return {
        "youngest first": share[youngest, first],
        "youngest before last": share[youngest, before_last],
        "youngest last": share[youngest, last],
        "oldest first": share[oldest, first],
        "oldest before last": share[oldest, before_last],
        "oldest last": share[oldest, last],
        "first year, lowest": start.min(),
        "first year, highest": start.max(),
        "smallest n": int(favourable["n"].min()),
        "oldest smallest n": int(favourable["n"].xs(oldest, level="age_band").min()),
        "all users last": answered.loc[answered["year"] == last, "favourable"].astype(bool).mean(),
    }


def _q2(core: pd.DataFrame) -> Expected:
    v = _q2_values(core)
    return {
        "fig-q2": [
            # title: youngest and oldest at the last year
            _whole(v["youngest last"]),
            _whole(v["oldest last"]),
            # labels at the last year, youngest and oldest
            _whole(v["youngest last"]),
            _whole(v["oldest last"]),
            # the range at the first year, then the smallest group in the footnote
            _whole(v["first year, lowest"]),
            _whole(v["first year, highest"]),
            f"{v['smallest n']:,}",
        ],
        "text-q2": [
            _whole(v["first year, lowest"]),
            _whole(v["first year, highest"]),
            _whole(v["youngest first"]),
            _whole(v["youngest last"]),
            _whole(v["oldest first"]),
            _whole(v["oldest last"]),
            f"{v['oldest smallest n']:,}",
            # the biggest drop of the youngest came with the 2026 question
            _whole(v["youngest before last"]),
            _whole(v["youngest last"]),
            # but they were already less favourable on the old question
            _whole(v["youngest before last"]),
            _whole(v["oldest before last"]),
            _whole(v["all users last"]),
        ],
    }


def _q3_values(core: pd.DataFrame) -> dict[str, float | int | str]:
    """Q3: distrust share among current AI users who answered the trust question."""
    users = core[core["ai_user"].fillna(False).astype(bool)]
    answered = users[users["distrust"].notna()]
    groups = answered.groupby(["exp_band", "year"], observed=True)["distrust"]
    distrust = groups.agg(n="count", share=lambda s: s.astype(bool).mean())
    distrust = distrust[distrust["n"] >= MIN_N]
    share = distrust["share"]
    bands = core["exp_band"].cat.categories
    novices, veterans = bands[0], bands[-1]
    years = sorted(int(y) for y in distrust.index.get_level_values("year").unique())
    first, middle, last = years[0], years[1], years[-1]
    ends = distrust[distrust.index.get_level_values("year").isin([first, last])]
    return {
        "novices first": share[novices, first],
        "novices middle": share[novices, middle],
        "novices last": share[novices, last],
        "veterans first": share[veterans, first],
        "veterans middle": share[veterans, middle],
        "veterans last": share[veterans, last],
        **{f"dot {band} {year}": value for (band, year), value in ends["share"].items()},
        "smallest n": int(ends["n"].min()),
    }


def _q3(core: pd.DataFrame) -> Expected:
    v = _q3_values(core)
    dots = [value for key, value in v.items() if key.startswith("dot ")]
    return {
        "fig-q3": [
            # title: veterans and novices at the last year
            _whole(v["veterans last"]),
            _whole(v["novices last"]),
            # value labels on the dots: every band at the first and the last year
            *(_whole(value) for value in dots),
            # the smallest plotted group in the footnote
            f"{v['smallest n']:,}",
        ],
        "text-q3": [
            _whole(v["novices first"]),
            _whole(v["veterans first"]),
            _whole(v["novices last"]),
            _whole(v["veterans last"]),
            _whole(v["novices middle"]),
            _whole(v["veterans middle"]),
        ],
    }


FEAR = "Concern over losing job skills or training an AI to replace you"
ETHICS = "Moral or ethical concerns"
NOT_AVOIDING = "I do not avoid using AI at work or school"


def _q4_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q4: the main reason for avoiding AI by age band, 2026, as row shares among everyone who
    answered the question and gave an age."""
    core, wide = data["survey_core"], data["survey_2026"]
    ages = core.loc[core["year"] == core["year"].max(), ["response_id", "age_band"]]
    d = wide[["response_id", "avoid"]].merge(ages, on="response_id", validate="one_to_one")
    d = d.dropna().astype({"avoid": str, "age_band": str})
    n = d["age_band"].value_counts()
    bands = [band for band in core["age_band"].cat.categories if n.get(band, 0) >= MIN_N]
    rows = pd.crosstab(d["age_band"], d["avoid"], normalize="index").loc[bands]
    young, old = bands[0], bands[-1]
    return {
        **{f"fear in {band}": rows.loc[band, FEAR] for band in bands},
        "fear young": rows.loc[young, FEAR],
        "fear old": rows.loc[old, FEAR],
        "ethics young": rows.loc[young, ETHICS],
        "ethics old": rows.loc[old, ETHICS],
        "not avoiding young": rows.loc[young, NOT_AVOIDING],
        "not avoiding old": rows.loc[old, NOT_AVOIDING],
        "smallest n": int(n[bands].min()),
    }


def _q4(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q4_values(data)
    by_band = [value for key, value in v.items() if key.startswith("fear in ")]
    return {
        "fig-q4": [
            # title: youngest and oldest band
            _whole(v["fear young"]),
            _whole(v["fear old"]),
            # labels on the fear segment, one per band; the smallest group in the footnote
            *(_whole(value) for value in by_band),
            f"{v['smallest n']:,}",
        ],
        "text-q4": [
            _whole(v["fear young"]),
            _whole(v["fear old"]),
            _whole(v["ethics young"]),
            _whole(v["ethics old"]),
            _whole(v["not avoiding young"]),
            _whole(v["not avoiding old"]),
            f"{v['smallest n']:,}",
        ],
    }


# Trust levels of the 2026 trust question, from least to most trust.
TRUST_LEVELS = [
    "I do not trust it for most work tasks",
    "I trust it for low-risk work tasks only",
    "I trust it when I can easily verify the output",
    "I trust it for many tasks, but not important work decisions",
    "I trust it for many tasks, including important work decisions",
]
NOT_A_STEP = "I do not use AI tools."


def _q5_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q5: share of each 2026 trust level that took each step before using an AI answer, among
    those who answered both questions; levels under MIN_N answers left out."""
    core, wide, multi = data["survey_core"], data["survey_2026"], data["survey_2026_multi"]
    steps = multi[multi["question"] == "verify_steps"].astype({"option": str})
    picked = pd.crosstab(steps["response_id"], steps["option"]).clip(upper=1)
    trust = wide[["response_id", "trust_2026"]].dropna().astype({"trust_2026": str})
    d = trust.merge(picked, left_on="response_id", right_index=True)
    n = d["trust_2026"].value_counts()
    shown = [level for level in TRUST_LEVELS if n.get(level, 0) >= MIN_N]
    rows = d.drop(columns="response_id").groupby("trust_2026").mean().loc[shown]
    cells = rows.drop(columns=NOT_A_STEP)
    least, most = shown[0], shown[-1]

    # the same respondents by experience band
    bands = core["exp_band"].cat.categories
    experience = core.loc[core["year"] == core["year"].max(), ["response_id", "exp_band"]]
    same = d[d["trust_2026"].isin(shown)].merge(experience, on="response_id").dropna()
    compare = same.groupby("exp_band", observed=True)["Compare against codebase context"].mean()

    return {
        **{f"cell {level} / {step}": cells.loc[level, step] for level in shown for step in cells},
        "as-is least": rows.loc[least, "Use as-is"],
        "as-is most": rows.loc[most, "Use as-is"],
        "docs least": rows.loc[least, "Read official docs"],
        "docs most": rows.loc[most, "Read official docs"],
        "largest level": n[shown].max() / n[shown].sum(),
        "novices compare": compare[bands[0]],
        "veterans compare": compare[bands[-1]],
        "smallest n": int(n[shown].min()),
        "left out n": int(n.drop(shown).max()),
    }


def _q5(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q5_values(data)
    cells = [value for key, value in v.items() if key.startswith("cell ")]
    return {
        "fig-q5": [
            # title: most trusting, then least trusting
            _whole(v["as-is most"]),
            _whole(v["as-is least"]),
            # one value per cell, then the footnote: smallest group, the small-group rule
            *(_whole(value) for value in cells),
            f"{v['smallest n']:,}",
            str(MIN_N),
        ],
        "text-q5": [
            _whole(v["as-is least"]),
            _whole(v["as-is most"]),
            _whole(v["docs least"]),
            _whole(v["docs most"]),
            _whole(v["largest level"]),
            _whole(v["novices compare"]),
            _whole(v["veterans compare"]),
            f"{v['left out n']:,}",
            str(MIN_N),
        ],
    }


# The horizon of the "want to use" column, quoted from the 2026 question wording (AICodeAgent:
# "Do you want to use any of the following in the next 6 months?").
AGENT_HORIZON_MONTHS = 6


def _q6_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q6: per coding agent, users / everyone who answered the used column, and admired
    mentions / user mentions; agents with at least MIN_N users. Also the share of those who
    answered the used column and left the want-to-use column empty."""
    core, multi = data["survey_core"], data["survey_2026_multi"]
    used = multi[multi["question"] == "agents_used"]
    admired = multi[multi["question"] == "agents_admired"]
    answered_used = set(used["response_id"])
    answered_want = set(multi.loc[multi["question"] == "agents_want", "response_id"])
    n = used["option"].astype(str).value_counts()
    kept = admired["option"].astype(str).value_counts().reindex(n.index, fill_value=0) / n
    share = n / used["response_id"].nunique()
    shown = n[n >= MIN_N].index
    by_use = share[shown].sort_values(ascending=False).index
    others = kept[shown].drop(by_use[:4]).sort_values(ascending=False).index

    last = core[core["year"] == core["year"].max()]
    non_users = last[last["response_id"].isin(used["response_id"]) & last["ai_user"].eq(False)]

    values: dict[str, float | int | str] = {}
    for rank, agent in enumerate(by_use[:4], start=1):
        values[f"used {rank}"], values[f"kept {rank}"] = share[agent], kept[agent]
    for rank, agent in enumerate(others[:2], start=1):
        values[f"other kept {rank}"], values[f"other used {rank}"] = kept[agent], share[agent]
    return values | {
        "shown": len(shown),
        "total": len(n),
        "hidden": len(n) - len(shown),
        "smallest n": int(n[shown].min()),
        "non-users": len(non_users),
        "want left empty": len(answered_used - answered_want) / len(answered_used),
    }


def _q6(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q6_values(data)
    return {
        "fig-q6": [
            # title: the two most used agents' keep shares
            _whole(v["kept 1"]),
            _whole(v["kept 2"]),
            # footnote: agents shown of all, the small-group rule, the smallest group
            str(v["shown"]),
            str(v["total"]),
            str(MIN_N),
            f"{v['smallest n']:,}",
        ],
        "text-q6": [
            _whole(v["used 1"]),
            _whole(v["kept 1"]),
            _whole(v["used 2"]),
            _whole(v["kept 2"]),
            _whole(v["used 3"]),
            _whole(v["used 4"]),
            _whole(v["kept 3"]),
            _whole(v["kept 4"]),
            _whole(v["other kept 1"]),
            _whole(v["other kept 2"]),
            _whole(v["other used 1"]),
            _whole(v["other used 2"]),
            # caveats: the question's horizon, users who left it empty, non-users in the base,
            # agents left out
            str(AGENT_HORIZON_MONTHS),
            _whole(v["want left empty"]),
            f"{v['non-users']:,}",
            str(MIN_N),
            str(v["hidden"]),
            str(v["total"]),
        ],
    }


# AIImpact_1..7 and AISat_1..7 in the order of the 2026 schema.
TASKS = [
    "design",
    "implementation",
    "review",
    "debugging_refactoring",
    "documentation",
    "architecture_exploration",
    "communication",
]


def _q7_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q7: per task, "Useful" or "Very useful" among everyone who answered the usefulness item
    ("Not applicable" kept), and "Somewhat" or "Greatly decreased" among everyone who answered
    the satisfaction item; and "Somewhat" or "Greatly improved" the same way."""
    wide = data["survey_2026"]
    useful, less, more, n = {}, {}, {}, {}
    for task in TASKS:
        impact = wide[f"impact_{task}"].dropna().astype(str)
        satisfaction = wide[f"sat_{task}"].dropna().astype(str)
        useful[task] = impact.isin(["Useful", "Very useful"]).mean()
        less[task] = satisfaction.isin(["Somewhat decreased", "Greatly decreased"]).mean()
        more[task] = satisfaction.isin(["Somewhat improved", "Greatly improved"]).mean()
        n[task] = min(len(impact), len(satisfaction))
    shown = [task for task in TASKS if n[task] >= MIN_N]
    by_use = sorted(shown, key=useful.get, reverse=True)
    top, second, third, last = by_use[0], by_use[1], by_use[2], by_use[-1]
    return {
        **{f"useful {task}": useful[task] for task in shown},
        **{f"less {task}": less[task] for task in shown},
        "top useful": useful[top],
        "top less": less[top],
        "top more": more[top],
        "second useful": useful[second],
        "third useful": useful[third],
        "second less": less[second],
        "third less": less[third],
        "last useful": useful[last],
        "last less": less[last],
        "smallest n": min(n[task] for task in shown),
    }


def _q7(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q7_values(data)
    bars = [value for key, value in v.items() if key.startswith(("useful ", "less "))]
    return {
        "fig-q7": [
            # title: the most useful task
            _whole(v["top useful"]),
            _whole(v["top less"]),
            # one label per bar, then the smallest group in the footnote
            *(_whole(value) for value in bars),
            f"{v['smallest n']:,}",
        ],
        "text-q7": [
            _whole(v["top useful"]),
            _whole(v["top less"]),
            _whole(v["second useful"]),
            _whole(v["third useful"]),
            _whole(v["second less"]),
            _whole(v["third less"]),
            _whole(v["last useful"]),
            _whole(v["last less"]),
            # caveat: the other side of the satisfaction question for the top task
            _whole(v["top more"]),
        ],
    }


# Countries named next to the top five in the Q8 map reading, and the one named in the middle.
CLOSE_TO_THE_TOP = ["US", "CA", "AU"]
IN_THE_MIDDLE = "ZA"
# Stricter minimums of answers per country, quoted in the Q8 caveat on the rank correlation.
STRICTER_MINIMUMS = [150, 200, 300]
GROWTH_START = "2022Q4"


def _q8_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q8: distrust among current AI users by country (ISO-2) in the last year with the trust
    question, countries with at least MIN_N answers; growth in GitHub developer accounts from
    2022 Q4 to Q2 of that year; Spearman as the correlation of ranks."""
    core, economy = data["survey_core"], data["gh_economy_quarter"]
    users = core[core["ai_user"].fillna(False).astype(bool) & core["distrust"].notna()]
    year = int(users["year"].max())
    last = users[users["year"] == year]
    by_country = last.groupby("iso2")["distrust"].agg(
        n="count", share=lambda s: s.astype(bool).mean()
    )
    developers = economy.pivot_table(index="iso2", columns="period", values="developers")
    growth_all = developers[f"{year}Q2"] / developers[GROWTH_START]
    stricter = {}
    for minimum in STRICTER_MINIMUMS:
        kept = by_country[by_country["n"] >= minimum]
        stricter[f"rho with at least {minimum}"] = (
            kept["share"].rank().corr(growth_all.reindex(kept.index).rank())
        )
    by_country = by_country[by_country["n"] >= MIN_N]
    share = by_country["share"]
    growth = growth_all.reindex(share.index)
    close = share[CLOSE_TO_THE_TOP]
    return {
        "highest": share.max(),
        "lowest": share.min(),
        "countries": len(share),
        "smallest n": int(by_country["n"].min()),
        "close to the top, low": close.min(),
        "close to the top, high": close.max(),
        "rho": share.rank().corr(growth.rank()),
        "slowest growth": growth.min(),
        "fastest growth": growth.max(),
        "in the middle": share[IN_THE_MIDDLE],
        **stricter,
    }


def _q8(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q8_values(data)
    countries, smallest = str(v["countries"]), f"{v['smallest n']:,}"
    rho = f"{v['rho']:.2f}"
    return {
        # title: highest and lowest; footnote: countries, the small-group rule, smallest group
        "fig-q8a": [_whole(v["highest"]), _whole(v["lowest"]), countries, str(MIN_N), smallest],
        "text-q8a": [
            _whole(v["lowest"]),
            _whole(v["highest"]),
            countries,
            str(MIN_N),
            _whole(v["close to the top, low"]),
            _whole(v["close to the top, high"]),
            _whole(v["in the middle"]),
        ],
        # title: rank correlation and countries; footnote: countries, rule, smallest group
        "fig-q8b": [rho, countries, countries, str(MIN_N), smallest],
        "text-q8b": [
            rho,
            countries,
            f"{v['slowest growth']:.1f}",
            f"{v['fastest growth']:.1f}",
            str(MIN_N),
            # caveat: the rank correlation with stricter minimums of answers per country
            *(str(minimum) for minimum in STRICTER_MINIMUMS),
            str(MIN_N),
            *(f"{v[f'rho with at least {minimum}']:.2f}" for minimum in STRICTER_MINIMUMS),
        ],
    }


def _languages() -> dict[str, str | None]:
    """Survey language -> GitHub language (None: no counterpart), read from the mapping file by
    path, so this script never imports or names the package."""
    (path,) = ROOT.glob("src/*/mapping_data/languages.csv")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    pairs = zip(table["survey_name"], table["github_name"], strict=True)
    return {name: github or None for name, github in pairs}


def _q9_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q9: per language, among respondents who worked with it, the share who also listed it as
    used with AI (an empty AI answer counts as not with AI); languages with at least
    MIN_N_LANGUAGE users and a GitHub counterpart; world pushers 2022 Q4 to the latest quarter;
    Spearman as the correlation of ranks."""
    multi, world = data["survey_2026_multi"], data["gh_language_world"]
    worked = multi[multi["question"] == "languages_worked"].astype({"option": str})
    ai = multi[multi["question"] == "languages_ai"].astype({"option": str})
    users = worked["option"].value_counts()
    both = ai.merge(worked, on=["response_id", "option"])["option"].value_counts()
    share = both.reindex(users.index, fill_value=0) / users
    github = pd.Series(_languages()).reindex(users.index)
    keep = users[(users >= MIN_N_LANGUAGE) & github.notna()].index
    pushers = world.pivot_table(index="language", columns="period", values="num_pushers")
    latest = world["period"].max()
    growth = github[keep].map(pushers[latest] / pushers[GROWTH_START])
    share = share[keep]
    by_share = share.sort_values(ascending=False)
    fastest = growth.idxmax()
    return {
        "languages": len(keep),
        "smallest n": int(users[keep].min()),
        "rho": share.rank().corr(growth.rank()),
        "highest": by_share.iloc[0],
        "second": by_share.iloc[1],
        "lowest": by_share.iloc[-1],
        "fastest growth": growth[fastest],
        "fastest growth share": share[fastest],
    }


def _q9(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q9_values(data)
    return {
        # title: the rank correlation; footnote: languages, the rule, the smallest group
        "fig-q9": [
            f"{v['rho']:.2f}",
            str(v["languages"]),
            str(MIN_N_LANGUAGE),
            f"{v['smallest n']:,}",
        ],
        "text-q9": [
            _whole(v["highest"]),
            _whole(v["second"]),
            _whole(v["lowest"]),
            str(v["languages"]),
            f"{v['rho']:.2f}",
            f"{v['fastest growth']:.1f}",
            _whole(v["fastest growth share"]),
            # caveat: a weak link across this few languages could also come by chance
            str(v["languages"]),
        ],
    }


# GitHub lists a topic or language for an economy and quarter only when it has more than 100
# pushers (data/README.md, "Innovation Graph threshold"); quoted in the Q10 caveats.
LISTING_THRESHOLD = 100
AI_TOPICS = ["chatgpt", "llm", "ai-agents", "mcp", "claude-code"]
AGENT_TOPICS = ["ai-agents", "mcp", "claude-code"]
TOPICS_FROM = "2022Q1"


def _q10_values(data: dict[str, pd.DataFrame]) -> dict[str, float | int | str]:
    """Q10: world pushers per AI topic and quarter (an unlisted quarter counts as 0), and world
    git pushes summed across economies."""
    topics, economy = data["gh_topic_world"], data["gh_economy_quarter"]
    periods = sorted(p for p in topics["period"].unique() if p >= TOPICS_FROM)
    t = topics[topics["topic"].isin(AI_TOPICS)]
    t = t.pivot_table(index="period", columns="topic", values="num_pushers")
    t = t.reindex(periods).fillna(0)
    chatgpt = t["chatgpt"]
    after_peak = chatgpt.loc[chatgpt.idxmax() :]
    last = periods[-1]
    year_before = periods[-5]
    start_of_year = f"{year_before[:4]}Q1"
    pushes = economy.groupby("period")["git_pushes"].sum() / 1e6
    # pushers per million world git pushes, against the chatgpt peak measured the same way
    peak_per_push = chatgpt.max() / pushes[chatgpt.idxmax()]
    agents_per_push = t.loc[last, AGENT_TOPICS] / pushes[last] / peak_per_push
    return {
        "chatgpt peak": chatgpt.max(),
        "chatgpt low after peak": after_peak.min(),
        "chatgpt last": chatgpt[last],
        "llm last": t.loc[last, "llm"],
        "claude-code last": t.loc[last, "claude-code"],
        "agents at the start of the year before": t.loc[start_of_year, AGENT_TOPICS].max(),
        "agents last, low": t.loc[last, AGENT_TOPICS].min(),
        "agents last, high": t.loc[last, AGENT_TOPICS].max(),
        "pushes at the chatgpt peak": pushes[chatgpt.idxmax()],
        "pushes a year before": pushes[year_before],
        "pushes last": pushes[last],
        "agents per push against the peak, low": agents_per_push.min(),
        "agents per push against the peak, high": agents_per_push.max(),
    }


def _q10(data: dict[str, pd.DataFrame]) -> Expected:
    v = _q10_values(data)

    def count(key: str) -> str:
        return f"{v[key]:,.0f}"

    return {
        "fig-q10": [count("claude-code last"), count("chatgpt peak")],
        "text-q10": [
            count("chatgpt peak"),
            count("chatgpt low after peak"),
            count("chatgpt last"),
            count("llm last"),
            count("agents at the start of the year before"),
            count("agents last, low"),
            count("agents last, high"),
            count("pushes at the chatgpt peak"),
            count("pushes a year before"),
            count("pushes last"),
            str(LISTING_THRESHOLD),
            # caveat: the agent topics against the chatgpt peak, per world git push
            f"{v['agents per push against the peak, low']:.1f}",
            f"{v['agents per push against the peak, high']:.1f}",
        ],
    }


def _conclusion(data: dict[str, pd.DataFrame]) -> Expected:
    """The conclusion quotes at most two numbers per part, each from the question it sums up."""
    core = data["survey_core"]
    q1, q2 = _q1_values(core), _q2_values(core)
    q5, q10 = _q5_values(data), _q10_values(data)
    return {
        "text-conclusion": [
            # use (Q1): the gap while the question stayed the same
            _points(q1["gap first"]),
            _points(q1["gap before last"]),
            # cooling (Q2): youngest and oldest at the last year
            _whole(q2["youngest last"]),
            _whole(q2["oldest last"]),
            # trust that depends on checking (Q5): use as-is, most and least trusting
            _whole(q5["as-is most"]),
            _whole(q5["as-is least"]),
            # what developers build (Q10)
            f"{q10['claude-code last']:,.0f}",
            f"{q10['chatgpt peak']:,.0f}",
        ]
    }


def expected_from_data(data: dict[str, pd.DataFrame]) -> Expected:
    """Every number the notebook shows, recomputed from the processed tables (keyed by table
    name, e.g. `survey_core`) and formatted as shown."""
    core = data["survey_core"]
    expected: Expected = {}
    expected.update(_setup(core))
    expected.update(_eda(core))
    expected.update(_eda_readings(core))
    expected.update(_q1(core))
    expected.update(_q2(core))
    expected.update(_q3(core))
    expected.update(_q4(data))
    expected.update(_q5(data))
    expected.update(_q6(data))
    expected.update(_q7(data))
    expected.update(_q8(data))
    expected.update(_q9(data))
    expected.update(_q10(data))
    expected.update(_conclusion(data))
    return expected


def main() -> int:
    tables = sorted((ROOT / "data/processed").glob("*.parquet"))
    data = {path.stem: pd.read_parquet(path) for path in tables}
    problems, verified = _review(load(), expected_from_data(data))
    if problems:
        print("\n".join(problems))
        return 1
    print(f"verified: {sum(verified.values())} numbers in {len(verified)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
