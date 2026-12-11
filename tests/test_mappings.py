import pytest

from trust_but_verify.innovation_graph import build_innovation_graph
from trust_but_verify.mappings import load_countries
from trust_but_verify.survey import RAW_FILES, build_core, read_columns


def test_countries_keep_namibia_and_leave_nomadic_unmapped():
    countries = load_countries()
    assert countries["Namibia"] == "NA" and countries["Nomadic"] is None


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
