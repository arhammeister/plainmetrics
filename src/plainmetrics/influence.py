"""Influential observations: do a few rows drive the results?"""

from __future__ import annotations

import numpy as np

from ._compat import get_fitted
from ._result import Result, format_number


def influence(model, cutoff: float = 1.0) -> Result:
    """Cook's distance: are a few observations steering the regression?

    Cook's distance measures how much all the fitted values move when one
    observation is left out.

    Parameters
    ----------
    model : fitted statsmodels OLS, WLS or GLM result
    cutoff : float, default 1.0
        Cook's distance above this counts as a problem. 1 is the classic rule
        of thumb (Cook and Weisberg, 1982); 4/n flags rows worth a look.

    Returns
    -------
    Result
        ``details["top"]`` lists the most influential rows with their Cook's
        distance, labelled by the data's own index when there is one.
    """
    model = get_fitted(model)
    try:
        infl = model.get_influence()
    except AttributeError as err:
        raise TypeError("This check works on statsmodels OLS, WLS and GLM results.") from err
    d = np.asarray(infl.cooks_distance[0], dtype=float)
    n = d.size
    watch = 4.0 / n
    labels = None
    data = getattr(model.model, "data", None)
    row_labels = getattr(data, "row_labels", None)
    if row_labels is not None and len(row_labels) == n:
        labels = list(row_labels)
    order = np.argsort(-np.nan_to_num(d, nan=-1.0))
    top = []
    for i in order[:5]:
        if not np.isfinite(d[i]) or d[i] <= watch:
            break
        top.append({"row": labels[i] if labels is not None else int(i), "cooks_d": float(d[i])})
    n_watch = int(np.sum(d > watch))
    n_bad = int(np.sum(d > cutoff))
    worst = float(np.nanmax(d))

    def _rows(items):
        return ", ".join(f"row {t['row']} ({format_number(t['cooks_d'], 2)})" for t in items)

    if n_bad:
        bad = [t for t in top if t["cooks_d"] > cutoff]
        verdict = (
            f"{n_bad} observation{'s have' if n_bad != 1 else ' has'} a large influence on the results "
            f"(Cook's distance above {cutoff:g}): {_rows(bad)}."
        )
        meaning = (
            "Leaving out one of these rows would change the fitted line a lot. The coefficients may "
            "say more about these few cases than about the data as a whole."
        )
        next_step = (
            "Look at these rows first: a typing error or a case from a different group should be "
            "fixed or removed, with a note in your write-up. If they are genuine, report the results "
            "with and without them, or use a robust regression such as smf.rlm('y ~ x', data=df).fit()."
        )
        problem = True
    else:
        verdict = (
            f"No single observation dominates the results. The largest Cook's distance is "
            f"{format_number(worst, 2)}, below the rule-of-thumb {cutoff:g}."
        )
        if n_watch:
            verdict += f" {n_watch} row{'s are' if n_watch != 1 else ' is'} above 4/n and worth a glance: {_rows(top[:3])}."
        meaning = (
            "Leaving out any one row would not change the fitted line much, so the results do not hang "
            "on a few cases."
        )
        next_step = "No change needed for this issue."
        problem = False
    return Result(
        test="Cook's distance (influential observations)",
        checks=(
            "Whether a few rows have an outsized pull on the results. Cook's distance measures how much "
            "the fitted values change when one row is left out."
        ),
        statistic=worst,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"top": top, "above_cutoff": n_bad, "above_4_over_n": n_watch, "cutoff": cutoff},
        statistic_name="largest Cook's distance",
        key="influence",
        outcome="problem" if problem else "ok",
        params={
            "n_bad": n_bad,
            "cutoff": f"{cutoff:g}",
            "worst": format_number(worst, 2),
            "n_watch": n_watch,
            "bad_rows": [(t["row"], format_number(t["cooks_d"], 2)) for t in top if t["cooks_d"] > cutoff],
            "watch_rows": [(t["row"], format_number(t["cooks_d"], 2)) for t in top[:3]],
        },
    )
