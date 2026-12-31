"""Make the synthetic Kopi Senja coffee-shop survey used in the storytelling guide.

The answers are simulated, not collected from real people. Run from the repository root:

    python docs/guide/make_coffee_shop.py

It rewrites src/plainmetrics/data/coffee_shop.csv with the same numbers every time (fixed seed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import plainmetrics as pm

OUT = Path(__file__).resolve().parents[2] / "src" / "plainmetrics" / "data" / "coffee_shop.csv"


def main() -> None:
    plan = pm.questionnaire(
        "pls_sem",
        ["service quality", "price fairness", "satisfaction", "loyalty"],
        paths={"satisfaction": ["service quality", "price fairness"], "loyalty": ["satisfaction"]},
        target=("this coffee shop", "kedai kopi ini"),
    )
    data = plan.practice_data(210, seed=20270101)
    rng = np.random.default_rng(7)
    loyalty = data[["LOY1", "LOY2", "LOY3", "LOY4"]].mean(axis=1)
    chance = 1 / (1 + np.exp(-(loyalty - loyalty.mean()) * 1.5))
    data.insert(3, "member", np.where(rng.uniform(size=len(data)) < chance, "Yes", "No"))
    data.insert(0, "respondent", range(1, len(data) + 1))
    data.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(data)} rows)")


if __name__ == "__main__":
    main()
