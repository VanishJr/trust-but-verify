import pycountry
import pytest

from trust_but_verify.innovation_graph import build_innovation_graph
from trust_but_verify.mappings import load_countries, load_iso3, load_languages
from trust_but_verify.survey import RAW_FILES, build_2026_multi, build_core, read_columns


def test_countries_keep_namibia_and_leave_nomadic_unmapped():
    countries = load_countries()
    assert countries["Namibia"] == "NA" and countries["Nomadic"] is None


def test_iso3_codes_match_pycountry():
    iso3 = load_iso3()
    codes = {code for code in load_countries().values() if code}
    assert set(iso3) == codes - {"XK"}  # Kosovo has no ISO 3166 code
    assert all(pycountry.countries.get(alpha_2=a2).alpha_3 == a3 for a2, a3 in iso3.items())
    assert iso3["NA"] == "NAM"


@pytest.mark.raw
def test_every_country_maps(raw_root):
    countries = load_countries()
    seen = set()
    for path in RAW_FILES.values():
        seen |= set(read_columns(raw_root / path, {"Country": "country"})["country"].dropna())
    assert sorted(seen - countries.keys()) == []
    assert [name for name, code in countries.items() if code is None] == ["Nomadic"]
    assert all(len(code) == 2 and code.isupper() for code in countries.values() if code)


@pytest.mark.raw
def test_mapped_countries_exist_on_github(raw_root):
    on_github = set(build_innovation_graph(raw_root)["gh_economy_quarter"]["iso2"])
    mapped = {code for code in load_countries().values() if code}
    assert sorted(mapped - on_github) == ["KP"]


@pytest.mark.raw
def test_core_builds_from_raw(raw_root):
    core = build_core(raw_root)
    assert core.groupby("year").size().to_dict() == {
        2023: 89184,
        2024: 65437,
        2025: 49191,
        2026: 30903,
    }


def test_languages_map_known_cases():
    languages = load_languages()
    assert languages["Bash/Shell (all shells)"] == "Shell" and languages["HTML/CSS"] == "HTML"
    assert languages["SQL"] is None and languages["MicroPython"] is None


@pytest.mark.raw
def test_every_2026_language_is_mapped_or_excluded(raw_root):
    languages = load_languages()
    multi = build_2026_multi(raw_root)
    for question in ("languages_worked", "languages_ai"):
        options = set(multi.loc[multi["question"] == question, "option"])
        assert sorted(options - languages.keys()) == [], question
    excluded = {name for name, github in languages.items() if github is None}
    assert excluded == {"SQL", "MicroPython", "Mojo", "Other, please specify"}


@pytest.mark.raw
def test_mapped_languages_exist_on_github(raw_root):
    on_github = set(build_innovation_graph(raw_root)["gh_language_world"]["language"])
    mapped = {github for github in load_languages().values() if github}
    assert sorted(mapped - on_github) == []
