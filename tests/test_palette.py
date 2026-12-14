import pytest

from trust_but_verify import palette
from trust_but_verify.palette import (
    AGE_COLOURS,
    BLUE,
    EXPERIENCE_COLOURS,
    GREY,
    LIGHT_BLUE,
    LIGHT_GREY,
    ORANGE,
    PALE_GREY,
    YELLOW,
)
from trust_but_verify.survey import AGE_BANDS, EXP_BANDS


def test_course_palette_values():
    assert (BLUE, ORANGE, YELLOW, GREY) == ("#2E75B6", "#E07B39", "#F5C842", "#AAAAAA")


def test_tints_for_context_and_scales():
    assert (LIGHT_GREY, PALE_GREY, LIGHT_BLUE) == ("#D9D9D9", "#EEEEEE", "#D5E3F0")
    blue = [int(BLUE[i : i + 2], 16) for i in (1, 3, 5)]
    assert LIGHT_BLUE == "#" + "".join(f"{round(c + 0.8 * (255 - c)):02X}" for c in blue)


def test_every_band_has_a_colour():
    assert list(EXPERIENCE_COLOURS) == EXP_BANDS and list(AGE_COLOURS) == AGE_BANDS


@pytest.mark.parametrize("colours", [EXPERIENCE_COLOURS, AGE_COLOURS])
def test_orange_is_youngest_blue_is_oldest_grey_between(colours):
    first, *middle, last = colours.values()
    assert first == ORANGE and last == BLUE and set(middle) == {GREY}


def test_module_holds_only_colour_constants():
    public = [v for k, v in vars(palette).items() if not k.startswith("_")]
    assert all(isinstance(v, (str, dict)) for v in public)
