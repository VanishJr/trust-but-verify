"""Colours shared by the notebook, the dashboard and the exported figures.

The course palette (colour-vision safe, no red and green):

- ORANGE marks the youngest or least experienced group (18-24, 0-4 years of coding).
- BLUE marks the oldest or most experienced group (65+, 20+ years of coding).
- GREY is context: the groups in between, drawn thin and labelled once.
- YELLOW is a third accent, kept for a chart that needs one.
- GREY_TEXT is for footnotes and for labels of grey groups.

A colour means the same thing on every chart.
"""

BLUE = "#2E75B6"
ORANGE = "#E07B39"
YELLOW = "#F5C842"
GREY = "#AAAAAA"
GREY_TEXT = "slategrey"

# Keyed by survey.EXP_BANDS and survey.AGE_BANDS, in their order.
EXPERIENCE_COLOURS = {"0-4": ORANGE, "5-9": GREY, "10-19": GREY, "20+": BLUE}
AGE_COLOURS = {
    "18-24": ORANGE,
    "25-34": GREY,
    "35-44": GREY,
    "45-54": GREY,
    "55-64": GREY,
    "65+": BLUE,
}
