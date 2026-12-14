"""Colours shared by the notebook, the dashboard and the exported figures.

The course palette (colour-vision safe, no red and green):

- BLUE and ORANGE are the two accents.
- GREY is context: groups or points that are not in focus, drawn thin and labelled once.
- YELLOW is a third accent, kept for a chart that needs one.
- GREY_TEXT is for footnotes and for labels of grey groups.
- LIGHT_GREY is a second context grey, for a segment that groups small answers.
- PALE_GREY is the faintest context grey, for "none of these" segments and empty map land.
- LIGHT_BLUE is BLUE mixed 80% with white, the light end of a continuous scale.

What the colours mean:

- Q1-Q5 (groups by age or experience): ORANGE marks the youngest or least experienced
  group (18-24, 0-4 years of coding), BLUE the oldest or most experienced (65+, 20+ years),
  GREY the groups in between. In Q4, ORANGE marks the reason in focus, named in orange in
  the title.
- Q6-Q10: a coloured word in the title has the same colour in the chart. BLUE is what the
  title is about, ORANGE what it is compared with, GREY context.
- Scatter plots without a named comparison: labelled points BLUE, the rest GREY.
- Continuous scales run from LIGHT_BLUE to BLUE.

A colour means the same thing on every chart.
"""

BLUE = "#2E75B6"
ORANGE = "#E07B39"
YELLOW = "#F5C842"
GREY = "#AAAAAA"
GREY_TEXT = "slategrey"
LIGHT_GREY = "#D9D9D9"
PALE_GREY = "#EEEEEE"
LIGHT_BLUE = "#D5E3F0"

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
