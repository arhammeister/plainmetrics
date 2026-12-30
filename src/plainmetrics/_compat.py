"""Small helpers that hide differences between statsmodels versions."""

from __future__ import annotations

import numpy as np


def call_tuple(func, *args, **kwargs):
    """Call a statsmodels test and get its classic tuple output.

    statsmodels 0.15 added a ``result_object`` argument and warns when it is
    missing. Older versions do not accept it. Results are indexable either way.
    """
    try:
        return func(*args, result_object=False, **kwargs)
    except TypeError as err:
        if "result_object" not in str(err):
            raise
        return func(*args, **kwargs)


def get_fitted(model):
    """Check that ``model`` looks like a fitted statsmodels regression."""
    if not (hasattr(model, "resid") and hasattr(model, "model")):
        raise TypeError(
            "Expected a fitted statsmodels regression, for example the result of "
            "smf.ols('y ~ x1 + x2', data=df).fit()."
        )
    return model


def resid_of(model):
    return np.asarray(model.resid, dtype=float)


def exog_of(model):
    return np.asarray(model.model.exog, dtype=float)


def has_constant(model) -> bool:
    k = getattr(model, "k_constant", None)
    if k is not None:
        return bool(k)
    exog = exog_of(model)
    return bool(np.any(np.all(exog == exog[0, :], axis=0)))


def check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, for example 0.05.")
    return alpha


def as_series(x, name: str = "series"):
    """Turn input into a clean 1-D float array, dropping missing values."""
    import pandas as pd

    s = pd.Series(np.asarray(x, dtype=float).ravel() if not isinstance(x, pd.Series) else x)
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.size < 10:
        raise ValueError(f"{name} needs at least 10 non-missing values; got {s.size}.")
    return s.to_numpy(dtype=float)
