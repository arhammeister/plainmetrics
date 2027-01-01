"""Content, criterion and nomological validity, and the PLS-SEM extras of plainmetrics 0.5.0."""

import pandas as pd

import plainmetrics as pm

ratings = pd.DataFrame(
    {"trust_1": [4, 4, 3, 4, 4, 3], "trust_2": [4, 3, 4, 4, 2, 4], "trust_3": [1, 2, 2, 3, 1, 2]}
)
print(pm.content_validity(ratings))

df = pm.datasets.load("corp_rep")
print(pm.criterion_validity(df, ["like_1", "like_2", "like_3"], "cusl_1", controls=["comp_1", "comp_2"]))
print(
    pm.nomological_validity(
        df,
        constructs={
            "like": ["like_1", "like_2", "like_3"],
            "cusa": "cusa",
            "loyalty": ["cusl_1", "cusl_2", "cusl_3"],
        },
        expected={("like", "cusa"): "+", ("cusa", "loyalty"): "+"},
    )
)

fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3
    LIKE =~ like_1 + like_2 + like_3
    CUSA =~ cusa
    CUSL =~ cusl_1 + cusl_2 + cusl_3
    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA
    """,
    bootstrap=500,
    seed=1,
)
print(fit.fit_indices())
print(fit.blindfolding())
print(fit.bca())
