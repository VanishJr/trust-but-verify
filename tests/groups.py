"""Reader groups used by the dashboard tests (sizes checked against the processed data)."""

MID = {"exp_band": "0-4"}
# 14 to 24 answers a year
SMALL = {"age_band": "65+", "exp_band": "0-4"}
# no answers at all; the role name is used only in the last survey year
EMPTY = {"role": "Site reliability engineer", "age_band": "65+", "country": "Germany"}
# a role name used only in the last two survey years
RENAMED = {"role": "AI/ML engineer"}
# enough respondents in the last year to be listed, under 100 on the questions themselves
SMALL_COUNTRY = {"country": "Indonesia"}
