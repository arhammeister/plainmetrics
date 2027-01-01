"""Property-based (fuzz) tests, added in 0.5.0.

Hypothesis throws many random and awkward inputs at the parts students touch first: reading files, formatting
numbers, the validity indices and the bootstrap helpers. Each test states a property that must hold for every
input (a range, an invariance, or "fails only with a clear message"). The nightly workflow runs them with many
more examples (HYPOTHESIS_PROFILE=nightly) against the newest library versions.
"""

import math
import os
import string

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.extra import numpy as hnp  # noqa: E402

import plainmetrics as pm  # noqa: E402
from plainmetrics import _pls_extras as px  # noqa: E402
from plainmetrics._result import format_number, format_p  # noqa: E402
from plainmetrics.easy import DataProblem  # noqa: E402

settings.register_profile(
    "default", max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "nightly", max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

finite = st.floats(allow_nan=False, allow_infinity=False, width=64, min_value=-1e12, max_value=1e12)


@given(st.one_of(st.floats(), st.integers(), st.none(), st.text(max_size=5)))
def test_format_number_never_fails(x):
    assert isinstance(format_number(x), str)


@given(st.one_of(st.floats(min_value=0, max_value=1), st.just(float("nan")), st.none()))
def test_format_p_is_a_p_value(p):
    text = format_p(p)
    assert text == "n/a" or text.startswith("<") or 0 <= float(text) <= 1


def ratings(low, high):
    return st.integers(3, 12).flatmap(
        lambda n: st.integers(1, 6).flatmap(
            lambda k: hnp.arrays(np.int64, (n, k), elements=st.integers(low, high))
        )
    )


@given(ratings(1, 4))
def test_content_validity_ranges(r):
    res = pm.content_validity(pd.DataFrame(r))
    t = res.details["items"]
    assert ((t["i_cvi"] >= 0) & (t["i_cvi"] <= 1)).all()
    assert (t["kappa"].dropna() <= 1 + 1e-12).all()
    assert res.details["s_cvi_ave"] == pytest.approx(t["i_cvi"].mean())
    assert 0 <= res.details["s_cvi_ua"] <= 1
    assert str(res) and res.text("verdict", "id")


@given(ratings(1, 3))
def test_lawshe_cvr_ranges(r):
    if r.shape[0] < 5:
        with pytest.raises(ValueError):
            pm.lawshe_cvr(pd.DataFrame(r))
        return
    t = pm.lawshe_cvr(pd.DataFrame(r)).details["items"]
    assert ((t["cvr"] >= -1) & (t["cvr"] <= 1)).all()
    assert (t["keep"] == (t["cvr"] >= t["cvr_critical"] - 1e-12)).all()


@given(ratings(1, 5), st.floats(0.5, 0.99))
def test_aikens_v_interval_contains_v(r, level):
    t = pm.aikens_v(pd.DataFrame(r), ci=level).details["items"]
    assert ((t["V"] >= 0) & (t["V"] <= 1)).all()
    assert ((t["ci_low"] <= t["V"] + 1e-12) & (t["V"] <= t["ci_high"] + 1e-12)).all()
    assert ((t["ci_low"] >= -1e-12) & (t["ci_high"] <= 1 + 1e-12)).all()
    assert ((t["p"] > 0) & (t["p"] <= 1)).all()


@given(hnp.arrays(np.float64, st.integers(20, 200), elements=finite), finite)
def test_bca_interval_is_ordered_and_inside_draws(t, t0):
    infl = np.linspace(-1, 1, 15)
    lo, hi = px.bca_interval(t0, t, infl, 0.95)
    if math.isnan(lo):
        assert not 0 < np.mean(t < t0) < 1
    else:
        assert t.min() - 1e-9 <= lo <= hi + 1e-9 <= t.max() + 2e-9


@given(hnp.arrays(np.float64, st.integers(8, 40), elements=st.floats(-1e6, 1e6, allow_nan=False)))
def test_spearman_depends_only_on_ranks(x):
    from scipy.stats import rankdata

    y = np.roll(x, 3) + np.arange(x.size)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return
    a = pm.spearman(x, y)
    b = pm.spearman(rankdata(x) * 2.5 - 100, rankdata(y))
    assert a.statistic == pytest.approx(b.statistic, abs=1e-9)
    assert a.p_value == pytest.approx(b.p_value, abs=1e-9)


names = st.text(alphabet=string.ascii_letters + string.digits + " _-%", min_size=1, max_size=12)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow], deadline=None)
@given(
    st.lists(names, min_size=1, max_size=5, unique_by=lambda s: s.strip().lower()),
    st.lists(
        st.lists(st.one_of(finite, st.text(max_size=6), st.none()), min_size=5, max_size=5), max_size=30
    ),
)
def test_load_reads_or_explains(tmp_path_factory, header, rows):
    """pm.load either returns a table or raises DataProblem with a message; it never crashes otherwise."""
    path = tmp_path_factory.mktemp("fuzz") / "data.csv"
    width = len(header)
    frame = pd.DataFrame([r[:width] for r in rows], columns=header) if rows else pd.DataFrame(columns=header)
    frame.to_csv(path, index=False)
    try:
        out = pm.load(str(path), show=False)
    except DataProblem as err:
        assert str(err)
    else:
        assert isinstance(out, pd.DataFrame)
        assert all(isinstance(c, str) for c in out.columns)


@settings(deadline=None)
@given(st.binary(max_size=400))
def test_load_survives_random_bytes(tmp_path_factory, blob):
    path = tmp_path_factory.mktemp("bytes") / "blob.csv"
    path.write_bytes(blob)
    try:
        out = pm.load(str(path), show=False)
    except DataProblem as err:
        assert str(err)
    else:
        assert isinstance(out, pd.DataFrame)
