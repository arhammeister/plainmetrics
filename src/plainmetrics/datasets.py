"""Small real datasets for examples and practice.

They ship inside the package, so they work offline (for example in an exam room or on Colab without a
download).
"""

from __future__ import annotations

from importlib import resources
from typing import Any

import pandas as pd

__all__ = ["available", "describe", "holzinger", "load", "political_democracy"]


def _read(name: str) -> pd.DataFrame:
    with resources.files("plainmetrics").joinpath("data").joinpath(name).open("r", encoding="utf-8") as fh:
        return pd.read_csv(fh)


def holzinger() -> pd.DataFrame:
    """Mental ability test scores of 301 seventh- and eighth-grade children (Holzinger & Swineford, 1939).

    Nine tests measure three abilities: visual (x1 visual perception, x2 cubes, x3 lozenges), textual
    (x4 paragraph comprehension, x5 sentence completion, x6 word meaning) and speed (x7 speeded addition,
    x8 speeded counting of dots, x9 speeded discrimination of capitals). Also: id, sex, ageyr, agemo,
    school (Pasteur or Grant-White) and grade. This is the classic example dataset for reliability and
    factor analysis (as distributed with R's lavaan package).

    Source: Holzinger, K. J., & Swineford, F. (1939). A study in factor analysis: The stability of a
    bi-factor solution. Supplementary Educational Monographs, 48. University of Chicago.
    """
    return _read("holzinger_swineford_1939.csv")


def political_democracy() -> pd.DataFrame:
    """Industrialization and political democracy in 75 developing countries (Bollen, 1989).

    x1-x3 measure industrialization in 1960 (GNP per capita, energy use per capita, share of labour force
    in industry). y1-y4 measure political democracy in 1960 and y5-y8 the same four indicators in 1965
    (press freedom, freedom of political opposition, fairness of elections, effectiveness of the elected
    legislature).

    Source: Bollen, K. A. (1989). Structural Equations with Latent Variables. Wiley.
    """
    return _read("political_democracy.csv")


def _data_dir() -> Any:
    return resources.files("plainmetrics").joinpath("data")


def available() -> dict[str, str]:
    """Every shipped dataset name, with its one-line description where there is one.

    >>> import plainmetrics as pm
    >>> "sleepstudy" in pm.datasets.available()
    True
    """
    out: dict[str, str] = {}
    for entry in sorted(_data_dir().iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".csv"):
            name = entry.name[: -len(".csv")]
            text = describe(name)
            out[name] = text.splitlines()[0] if text else ""
    return out


def describe(name: str) -> str:
    """What a dataset holds and where it comes from (empty when no description is shipped)."""
    _check_name(name)
    about = _data_dir().joinpath(f"{name}.txt")
    return about.read_text(encoding="utf-8").strip() if about.is_file() else ""


def load(name: str) -> pd.DataFrame:
    """Load a shipped dataset by name as a pandas DataFrame.

    Raises
    ------
    KeyError
        If there is no dataset with that name; the message lists the names that exist.
    """
    _check_name(name)
    if not _data_dir().joinpath(f"{name}.csv").is_file():
        names = ", ".join(available()) or "none"
        raise KeyError(f"No dataset called {name!r}. Available datasets: {names}.")
    return _read(f"{name}.csv")


def _check_name(name: str) -> None:
    # Only plain names: no paths, so nothing outside the package's data folder can be read.
    if not isinstance(name, str) or not name or not all(c.isalnum() or c == "_" for c in name):
        raise ValueError(
            f"A dataset name holds only letters, digits and underscores; got {name!r}. "
            "See plainmetrics.datasets.available() for the names."
        )
