"""Multilevel (mixed) models with plainmetrics, on two classic datasets.

Run:  python examples/multilevel_example.py
"""

import plainmetrics as pm
from plainmetrics.multilevel import compare_multilevel, group_center, icc, multilevel

# 1. Students in schools (High School and Beyond, Raudenbush & Bryk, 2002) -------------------------
hsb = pm.datasets.load("hsb")

# Do the schools matter? The ICC of an empty model.
print(icc(hsb, outcome="mathach", groups="school"))

# Separate the effect of a student's SES within the school from the school's average SES.
hsb = group_center(hsb, "ses", groups="school")
fit = multilevel(
    "mathach ~ ses_within + ses_mean + catholic",
    hsb,
    groups="school",
    re_formula="~ ses_within",  # the SES slope may differ between schools
)
print(fit)
print(fit.write_up())

# 2. Repeated measures (lme4 sleepstudy, Belenky et al., 2003) --------------------------------------
sleep = pm.datasets.load("sleepstudy")
m0 = multilevel("Reaction ~ Days", sleep, groups="Subject")
m1 = multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")
print(compare_multilevel(m0, m1))  # is the random slope worth it?
print(m1.explain(language="id"))  # the same reading in Bahasa Indonesia
print(pm.advise(m1))
