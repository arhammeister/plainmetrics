"""Small real datasets for examples and practice.

They ship inside the package, so they work offline (for example in an exam room or on Colab without a
download).
"""

from __future__ import annotations

from importlib import resources

import pandas as pd

__all__ = ["holzinger", "political_democracy"]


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
