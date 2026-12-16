"""Tests on the committed processed tables; they need no raw data and run in CI."""

import pandas as pd
import pytest

from trust_but_verify.build import PROCESSED, TABLES, main
from trust_but_verify.survey import AGE_BANDS, ATTITUDES, EXP_BANDS, TRUST_LEVELS

EXPECTED_ROWS = {2023: 89_184, 2024: 65_437, 2025: 49_191, 2026: 30_903}


def test_rows_per_year(core):
    assert core.groupby("year").size().to_dict() == EXPECTED_ROWS


def test_response_ids_unique_within_year(core):
    assert not core.duplicated(["year", "response_id"]).any()


def test_categories_are_fixed(core):
    assert list(core["exp_band"].cat.categories) == EXP_BANDS
    assert list(core["age_band"].cat.categories) == AGE_BANDS
    assert list(core["attitude"].cat.categories) == ATTITUDES
    assert list(core["trust"].cat.categories) == TRUST_LEVELS


def test_no_trust_answers_in_2026(core):
    assert core.loc[core["year"] == 2026, "trust"].isna().all()


def test_2026_tables_cover_the_2026_respondents(core, survey_2026, survey_2026_multi):
    ids_2026 = set(core.loc[core["year"] == 2026, "response_id"])
    assert set(survey_2026["response_id"]) == ids_2026
    assert set(survey_2026_multi["response_id"]) <= ids_2026


def test_2026_tables_join_one_to_one(core, survey_2026, survey_2026_multi):
    ids = core.loc[core["year"] == 2026, "response_id"]
    assert ids.is_unique and survey_2026["response_id"].is_unique
    assert set(survey_2026["response_id"]) == set(ids)
    assert set(survey_2026_multi["response_id"]) <= set(ids)


def test_github_tables_exclude_eu(gh_economy_quarter):
    assert "EU" not in set(gh_economy_quarter["iso2"]) and "NA" in set(gh_economy_quarter["iso2"])


def test_processed_files_are_small():
    for name in TABLES:
        assert (PROCESSED / f"{name}.parquet").stat().st_size < 20 * 1024**2, name


@pytest.mark.raw
def test_rebuild_matches_committed(tmp_path, raw_root):
    main(raw_root, tmp_path, download=False)
    for name in TABLES:
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / f"{name}.parquet"),
            pd.read_parquet(PROCESSED / f"{name}.parquet"),
            obj=name,
        )


def test_only_current_ai_users_were_asked_every_year(core):
    users = core[core["ai_user"].fillna(False).astype(bool)]
    non_users = core[core["ai_user"].eq(False).fillna(False)]

    def asked(df, column):
        return df.groupby("year")[column].agg(lambda s: s.notna().mean())

    assert (asked(users, "attitude") > 0.99).all()
    assert (asked(users, "trust").loc[[2023, 2024, 2025]] > 0.98).all()
    assert (
        asked(non_users, "attitude").loc[2026] < 0.001
        and asked(non_users, "trust").loc[2024] < 0.001
    )
    assert asked(non_users, "attitude").loc[2025] > 0.98
