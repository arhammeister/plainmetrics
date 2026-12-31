"""Conjoint analysis with plainmetrics, on two real datasets.

1. Rating-based conjoint: 100 people rated 13 tea profiles (R package conjoint's tea data).
2. Choice-based conjoint: 235 Dutch travellers chose between two train trips (R package mlogit's Train data).
3. Building profiles for a new study with pm.conjoint_design().

Run:  python examples/conjoint_example.py
"""

import plainmetrics as pm

# --- 1. Rating-based conjoint ------------------------------------------------------------------------
tea = pm.datasets.load("tea_conjoint")
levels = {
    "price": ["low", "medium", "high"],
    "variety": ["black", "green", "red"],
    "kind": ["bags", "granulated", "leafy"],
    "aroma": ["yes", "no"],
}
fit = pm.conjoint(
    tea,
    "rating",
    ["price", "variety", "kind", "aroma"],
    respondent="respondent",
    levels=levels,
    ordered={"price": "decreasing"},  # we expect a higher price to be liked less
)
print(fit)  # the full plain-language reading, with checks
print(fit.importance)  # average (per person) and aggregate importance, in %

# Market simulator: which of these teas would people pick?
products = {
    "Premium leafy": {"price": "high", "variety": "black", "kind": "leafy", "aroma": "yes"},
    "Budget bags": {"price": "low", "variety": "black", "kind": "bags", "aroma": "no"},
    "Green granulated": {"price": "medium", "variety": "green", "kind": "granulated", "aroma": "yes"},
}
print(fit.simulate(products))

# What to do about the checks
print(pm.advise(fit))

# The same reading in Bahasa Indonesia
print(fit.summary(language="id"))

# --- 2. Choice-based conjoint ------------------------------------------------------------------------
train = pm.datasets.load("train_choice")
cbc = pm.choice_conjoint(
    train,
    "chosen",
    ["time", "change", "comfort"],
    choice_set="choice_set",
    respondent="respondent",
    price="price",  # numeric price in euros -> willingness to pay
    linear=["time", "change"],  # minutes and number of changes enter as numbers
    levels={"comfort": ["low", "medium", "high"]},
    ordered={"comfort": "increasing"},
)
print(cbc)
print(cbc.wtp)  # euros a traveller would pay for each improvement, with 95% CIs
print(cbc.write_up())

# --- 3. A design for a new study ---------------------------------------------------------------------
design = pm.conjoint_design(
    {
        "price": ["Rp15k", "Rp20k", "Rp25k"],
        "size": ["small", "medium", "large"],
        "sugar": ["less", "normal", "extra"],
    },
    n_profiles=9,
)
print(design)
