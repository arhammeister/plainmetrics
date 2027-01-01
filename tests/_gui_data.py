"""Small data sets and filled-in values for running every form of the no-code app in tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def survey(n: int = 150, seed: int = 3) -> pd.DataFrame:
    """A made-up survey: three scales of three 1-5 items, groups, before/after, x/m/w/y."""
    rng = np.random.default_rng(seed)
    trust = rng.normal(size=n)
    price = rng.normal(size=n)
    loyal = 0.5 * trust + 0.3 * price + rng.normal(scale=0.8, size=n)
    frame = pd.DataFrame(index=range(n))
    for name, latent in (("t", trust), ("p", price), ("l", loyal)):
        for k in (1, 2, 3):
            frame[f"{name}{k}"] = np.clip(np.round(3 + latent + rng.normal(scale=0.6, size=n)), 1, 5)
    frame["x"] = rng.normal(size=n)
    frame["w"] = rng.normal(size=n)
    frame["m"] = 0.6 * frame["x"] + rng.normal(size=n)
    frame["y"] = 0.4 * frame["m"] + 0.2 * frame["x"] * frame["w"] + rng.normal(size=n)
    frame["gender"] = rng.choice(["male", "female"], size=n)
    frame["branch"] = rng.choice(["A", "B", "C"], size=n)
    frame["score"] = rng.normal(70, 10, size=n) + (frame["branch"] == "C") * 5
    frame["before"] = rng.normal(60, 8, size=n)
    frame["after"] = frame["before"] + rng.normal(2, 4, size=n)
    frame["bought"] = rng.choice(["yes", "no"], size=n)
    frame["rating"] = rng.integers(1, 6, size=n)
    frame["region"] = rng.choice([f"r{i}" for i in range(10)], size=n)
    frame["id"] = [f"p{i}" for i in range(n)]
    frame["treated"] = (rng.random(n) < 0.5).astype(int)
    frame["post"] = (rng.random(n) < 0.5).astype(int)
    frame["outcome"] = 10 + 2 * frame["treated"] * frame["post"] + rng.normal(size=n)
    frame["time"] = rng.exponential(10, size=n).round(2) + 0.1
    frame["event"] = (rng.random(n) < 0.7).astype(int)
    frame["spend"] = np.maximum(0, rng.normal(1, 2, size=n))
    frame["input1"] = rng.uniform(1, 5, size=n)
    frame["output1"] = frame["input1"] * rng.uniform(0.5, 1.5, size=n)
    return frame


def series(n: int = 120, seed: int = 5) -> pd.DataFrame:
    """Two cointegrated random walks and a seasonal monthly series."""
    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.normal(size=n))
    b = a + rng.normal(scale=0.5, size=n)
    month = np.arange(n) % 12
    sales = 100 + 0.3 * np.arange(n) + 10 * np.sin(2 * np.pi * month / 12) + rng.normal(size=n)
    returns = rng.standard_t(5, size=n)
    return pd.DataFrame({"a": a, "b": b, "sales": sales, "returns": returns})


def friedman_long(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for person in range(15):
        base = rng.normal(5, 1)
        for k, condition in enumerate(["c1", "c2", "c3"]):
            rows.append(
                {
                    "person": f"s{person}",
                    "condition": condition,
                    "value": base + k * 0.5 + rng.normal(scale=0.5),
                }
            )
    return pd.DataFrame(rows)


def experts4() -> pd.DataFrame:
    """Eight made-up experts rating four items on a 1-4 relevance scale."""
    return pd.DataFrame(
        {
            "i1": [4, 4, 3, 4, 4, 3, 4, 4],
            "i2": [3, 4, 4, 3, 4, 4, 3, 4],
            "i3": [2, 1, 3, 2, 2, 1, 2, 3],
            "i4": [4, 3, 4, 4, 2, 4, 4, 3],
        }
    )


def experts3() -> pd.DataFrame:
    """Ten made-up experts rating four items 1 = not necessary, 2 = useful, 3 = essential."""
    return pd.DataFrame(
        {
            "i1": [3, 3, 3, 3, 3, 3, 3, 3, 3, 2],
            "i2": [3, 2, 3, 2, 3, 1, 3, 2, 3, 3],
            "i3": [1, 2, 1, 2, 2, 1, 2, 1, 3, 2],
            "i4": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        }
    )


#: form key -> (data maker or None, values)
VALUES: dict[str, tuple[Any, dict[str, Any]]] = {
    "core.analyze": (survey, {"y": "y", "x": ["x", "m"]}),
    "core.ask": (survey, {"question": "does x affect y?"}),
    "core.which_method": (None, {"outcome": "number", "goal": "compare", "groups": 3}),
    "core.describe": (survey, {"columns": ["score", "branch"]}),
    "core.correlation": (survey, {"columns": ["x", "m", "y"], "method": "spearman"}),
    "core.compare": (survey, {"y": "score", "group": "branch"}),
    "core.independent_ttest": (survey, {"y": "score", "group": "gender"}),
    "core.paired_ttest": (survey, {"x": "before", "y": "after"}),
    "core.one_sample_ttest": (survey, {"x": "score", "mu": 70}),
    "core.anova_oneway": (survey, {"y": "score", "group": "branch", "method": "welch"}),
    "core.posthoc": (survey, {"y": "score", "group": "branch", "method": "games-howell"}),
    "core.mann_whitney": (survey, {"y": "score", "group": "gender"}),
    "core.kruskal_wallis": (survey, {"y": "score", "group": "branch"}),
    "core.group_assumptions": (survey, {"y": "score", "group": "branch"}),
    "core.levene": (survey, {"y": "score", "group": "branch"}),
    "core.wilcoxon_signed_rank": (survey, {"x": "before", "y": "after"}),
    "core.friedman": (friedman_long, {"y": "value", "within": "condition", "subject": "person"}),
    "core.chi_square": (survey, {"x": "gender", "y": "branch"}),
    "core.fisher_exact": (survey, {"x": "gender", "y": "bought"}),
    "core.mcnemar": (survey, {"x": "gender", "y": "bought"}),
    "core.normality_tests": (survey, {"model_or_series": "score"}),
    "core.power_ttest": (None, {"d": 0.5, "power": 0.8}),
    "core.power_anova": (None, {"f": 0.25, "power": 0.8, "groups": 3}),
    "core.power_regression": (None, {"f2": 0.15, "power": 0.8, "predictors": 3}),
    "core.power_correlation": (None, {"r": 0.3, "power": 0.8}),
    "management.questionnaire": (None, {"technique": "pls_sem", "constructs": "trust, price, loyalty"}),
    "management.read_questionnaire": (survey, {}),
    "management.reliability": (
        survey,
        {
            "scales": "trust: t1, t2, t3\nprice: p1, p2, p3\nloyalty: l1, l2, l3",
            "reverse": ["t3"],
            "lowest": 1,
            "highest": 5,
        },
    ),
    "management.content_validity": (experts4, {"ratings": ["i1", "i2", "i3", "i4"]}),
    "management.lawshe_cvr": (experts3, {"ratings": ["i1", "i2", "i3", "i4"]}),
    "management.aikens_v": (experts4, {"ratings": ["i1", "i2", "i3", "i4"], "low": 1, "high": 4}),
    "management.criterion_validity": (survey, {"measure": ["t1", "t2", "t3"], "criterion": "y"}),
    "management.cronbach_alpha": (survey, {"items": ["t1", "t2", "t3"]}),
    "management.efa": (survey, {"data": ["t1", "t2", "t3", "p1", "p2", "p3"], "n_factors": 2}),
    "management.kmo": (survey, {"data": ["t1", "t2", "t3", "p1", "p2", "p3"]}),
    "management.parallel_analysis": (survey, {"data": ["t1", "t2", "t3", "p1", "p2", "p3"]}),
    "management.cfa": (survey, {"model": "trust =~ t1 + t2 + t3\nprice =~ p1 + p2 + p3"}),
    "management.sem": (
        survey,
        {
            "model": "trust =~ t1 + t2 + t3\nprice =~ p1 + p2 + p3\nloyal =~ l1 + l2 + l3\nloyal ~ trust + price"
        },
    ),
    "management.pls_sem": (
        survey,
        {
            "measurement": "Trust =~ t1 + t2 + t3\nPrice =~ p1 + p2 + p3\nLoyal =~ l1 + l2 + l3",
            "structural": "Loyal ~ Trust + Price",
            "bootstrap": 200,
        },
    ),
    "management.measurement_invariance": (survey, {"model": "trust =~ t1 + t2 + t3", "group": "gender"}),
    "management.mediation": (survey, {"x": "x", "m": ["m"], "y": "y"}),
    "management.moderation": (survey, {"x": "x", "w": "w", "y": "y"}),
    "management.moderated_mediation": (survey, {"x": "x", "m": ["m"], "y": "y", "w": "w", "stage": "b"}),
    "management.kmeans": (survey, {"columns": ["x", "m", "y"], "k": 3}),
    "management.hierarchical": (survey, {"columns": ["x", "m", "y"], "k": 3}),
    "management.pca": (survey, {"columns": ["t1", "t2", "t3", "p1"]}),
    "management.conjoint": (
        lambda: __import__("plainmetrics").datasets.load("tea_conjoint"),
        {
            "response": "rating",
            "attributes": ["price", "variety", "kind", "aroma"],
            "respondent": "respondent",
        },
    ),
    "management.multilevel": (survey, {"y": "score", "x": ["x"], "groups": "region"}),
    "management.icc": (survey, {"outcome": "score", "groups": "region"}),
    "econometrics.diagnose": (survey, {"y": "y", "x": ["x", "m"]}),
    "econometrics.vif": (survey, {"model_or_data": ["x", "m", "w"]}),
    "econometrics.stationarity": (series, {"series": "a"}),
    "econometrics.granger": (series, {"y": "b", "x": "a", "maxlag": 2}),
    "econometrics.engle_granger": (series, {"y": "b", "x": "a"}),
    "econometrics.johansen": (series, {"data": ["a", "b"]}),
    "econometrics.arch_lm": (series, {"model_or_series": "returns"}),
    "econometrics.hp_filter": (series, {"x": "sales"}),
    "econometrics.stl": (series, {"x": "sales", "period": 12}),
    "econometrics.mann_kendall": (series, {"x": "sales"}),
    "econometrics.did": (survey, {"outcome": "outcome", "treated": "treated", "post": "post"}),
    "econometrics.match": (survey, {"treatment": "treated", "covariates": ["x", "w"], "outcome": "outcome"}),
    "econometrics.kaplan_meier": (survey, {"time": "time", "event": "event", "group": "gender"}),
    "econometrics.logrank": (survey, {"time": "time", "event": "event", "group": "gender"}),
    "econometrics.ordered": (survey, {"y": "rating", "x": ["x"]}),
    "econometrics.multinomial": (survey, {"y": "branch", "x": ["x"]}),
    "econometrics.tobit": (survey, {"y": "spend", "x": ["x"]}),
    "econometrics.dea": (survey, {"inputs": ["input1"], "outputs": ["output1"]}),
}
