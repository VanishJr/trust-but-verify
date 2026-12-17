# Data

The notebook and the dashboard read only the small Parquet files in `processed/`. They are built from two public sources, pinned to fixed commits, by one command:

```
uv sync
make data
```

`make data` downloads the raw files into `raw/` (git-ignored, about 590 MB), checks each one against the size and SHA-256 pinned in `src/trust_but_verify/sources.py`, and rewrites the six files in `processed/`. A rebuild from the same raw files gives byte-identical output.

## Sources

| | Stack Overflow Developer Survey | GitHub Innovation Graph |
|---|---|---|
| Publisher | Stack Exchange Inc. | GitHub |
| Repository | [StackExchange/Survey](https://github.com/StackExchange/Survey) | [github/innovationgraph](https://github.com/github/innovationgraph) |
| Pinned commit | `9dd5c163b7ec09ce5503f711c37a99dbd80ff3c7` | `db6ccdf6a8938e10a4304447e3e302562fda3e64` |
| Files | `packages/archive/2023/results.csv`, `2024/results.csv`, `2025/results.csv`, `2026/survey_results_public.csv`, and each year's schema file | `data/developers.csv`, `git_pushes.csv`, `languages.csv`, `topics.csv` |
| Licence | Open Database License (ODbL) 1.0; contents under DbCL 1.0 | CC0 1.0 |

## Licences of the processed files

- `survey_*.parquet` are derived from the Stack Overflow Developer Survey and are released under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Attribution: "Stack Overflow Developer Survey, Stack Exchange Inc."
- `gh_*.parquet` are derived from the GitHub Innovation Graph and are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

## Tables

| File | Rows | One row per |
|---|---|---|
| `survey_core.parquet` | 234,715 | Survey respondent, 2023–2026: age band, years coding and experience band, role, country and ISO code, current AI user, attitude to AI, trust in the accuracy of AI output |
| `survey_2026.parquet` | 30,903 | 2026 respondent: trust in AI output (new scale), reasons for avoiding AI, usefulness and change in job satisfaction for seven tasks; original answer labels |
| `survey_2026_multi.parquet` | 242,998 | 2026 respondent × multi-select question × chosen option: languages worked with, languages used with AI, steps before using AI output, coding agents used, wanted for the next six months and admired |
| `gh_economy_quarter.parquet` | 5,862 | Economy × quarter, 2020 Q1 – 2026 Q2: developer accounts and git pushes |
| `gh_language_world.parquet` | 8,326 | Language × quarter: pushers summed across economies |
| `gh_topic_world.parquet` | 25,161 | Repository topic × quarter: pushers summed across economies |

## Things to know

- **Current AI user (`ai_user`).** 2023–2024: answered "Yes". 2025: any "Yes, …" frequency. 2026: ticked at least one kind of AI tool. In 2026, 96 respondents ticked a tool and also "I don't use AI tools"; they count as users, because the survey itself showed them the AI questions. Respondents who skipped the question have no value.
- **Who was asked.** The attitude and trust questions were shown to different groups each year: AI users and those planning to use AI in 2023; the same for attitude but AI users only for trust in 2024; everyone in 2025; AI users only for attitude in 2026. Compare them across years among current AI users only (`ai_user`), the one group asked every year.
- **Trust in 2026.** The 2023–2025 trust question was not asked in 2026; `trust` is empty for that year. 2026 has a different question on a different scale (`trust_2026` in `survey_2026`).
- **Missing answers.** The survey files write a skipped question as `NA`; it is read as missing. Respondents who skipped a question stay in the table with an empty value.
- **Country codes.** `iso2` is ISO 3166-1 alpha-2. Namibia's code is the text `NA`, not a missing value; "Nomadic" has no code. Mapping tables: `src/trust_but_verify/mapping_data/`.
- **Innovation Graph threshold.** GitHub lists a language or topic for an economy and quarter only when it has more than 100 pushers, so `gh_language_world` and `gh_topic_world` totals are lower bounds, and small economies are missing from them.
- **EU.** The Innovation Graph `EU` row is an aggregate of member economies and is excluded from every table and total.
- **Public activity only.** The Innovation Graph covers public activity on GitHub.
