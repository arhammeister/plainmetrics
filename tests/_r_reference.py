"""Shared helpers for the 0.4.0 model tests: the data sets and R's reference numbers.

tests/data/*.csv are made by tests/data/make_data.py; tests/data/r_reference.json
by tests/r/reference.R, which records the R and package versions it used.
"""

import json
from functools import cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


@cache
def reference() -> dict:
    with open(DATA / "r_reference.json", encoding="utf-8") as fh:
        return json.load(fh)


def data(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def values(d: dict) -> list:
    """The numbers of a named R vector, in R's order."""
    return list(d.values()) if isinstance(d, dict) else list(d)
