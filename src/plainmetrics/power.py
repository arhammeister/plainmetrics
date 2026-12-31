"""Power analysis and sample size: how many people do you need, or how much power does your sample have?

Give all but one of effect size, sample size and power, and plainmetrics solves for the missing one,
like R's pwr package and G*Power. Effect sizes follow Cohen (1988): d for t tests, f for ANOVA, f2 for
regression, r for correlations and w for chi-square tests.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

from ._msgresult import M, MsgResult, make_result
from ._result import format_number

__all__ = ["power_ttest", "power_anova", "power_regression", "power_correlation", "power_chisq"]

_COHEN = {
    "d": (0.2, 0.5, 0.8),
    "f": (0.10, 0.25, 0.40),
    "f2": (0.02, 0.15, 0.35),
    "r": (0.10, 0.30, 0.50),
    "w": (0.10, 0.30, 0.50),
}


def _check(alpha, power, n, es, min_n):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, for example 0.05.")
    given = [v is not None for v in (es, n, power)]
    if sum(given) != 2:
        raise ValueError(
            "Give exactly two of the effect size, the sample size and power; plainmetrics solves for the third."
        )
    if power is not None and not 0 < power < 1:
        raise ValueError("power must be between 0 and 1, for example 0.80.")
    if n is not None and n < min_n:
        raise ValueError(f"The sample size must be at least {min_n} for this test.")
    if es is not None and es <= 0:
        raise ValueError("The effect size must be above 0 (use its absolute value).")


def _solve(fn, target, lo, hi):
    """Find x in [lo, hi] with fn(x) = target (fn increasing)."""
    g = lambda x: fn(x) - target  # noqa: E731
    if g(hi) < 0:
        hi2 = hi
        while g(hi2) < 0 and hi2 < 1e7:
            hi2 *= 2
        hi = hi2
    return float(optimize.brentq(g, lo, hi, xtol=1e-10))


def _three_way(pw, es, n, power, es_hi: float, n_lo: float, n_hi: float) -> tuple[float, float, float, str]:
    """Solve pw(effect, n) = power for whichever of the three is missing."""
    if n is None:
        return float(es), _solve(lambda x: pw(es, x), power, n_lo, n_hi), float(power), "n"
    if es is None:
        return _solve(lambda x: pw(x, n), power, 1e-6, es_hi), float(n), float(power), "effect"
    return float(es), float(n), pw(es, n), "power"


def _label(es: float, kind: str) -> tuple[str, str]:
    small, medium, large = _COHEN[kind]
    size = "large" if es >= large else "medium" if es >= medium else "small" if es >= small else "very small"
    return size, {"large": "besar", "medium": "sedang", "small": "kecil", "very small": "sangat kecil"}[size]


def _result(key, name, checks, solved, es, es_name, kind, n, n_label, power, alpha, details):
    size_en, size_id = _label(es, kind)
    es_txt = f"{es_name} = {format_number(es)} ({size_en})"
    es_txt_id = f"{es_name} = {format_number(es)} ({size_id})"
    n_round = math.ceil(n - 1e-9)
    if solved == "n":
        verdict = M(
            "You need {n} {nl} to have {p}% power to detect {e} at alpha = {a}.",
            "Anda butuh {n} {nl_id} agar punya daya uji {p}% untuk mendeteksi {e_id} pada alpha = {a}.",
            n=n_round,
            nl=n_label[0],
            nl_id=n_label[1],
            p=round(power * 100),
            e=es_txt,
            e_id=es_txt_id,
            a=format_number(alpha, 2),
        )
        stat = None
        stat_name = "n"
    elif solved == "power":
        verdict = M(
            "With {n} {nl}, power to detect {e} at alpha = {a} is {p}%.",
            "Dengan {n} {nl_id}, daya uji untuk mendeteksi {e_id} pada alpha = {a} adalah {p}%.",
            n=format_number(n, 0) if n >= 1000 else int(round(n)),
            nl=n_label[0],
            nl_id=n_label[1],
            e=es_txt,
            e_id=es_txt_id,
            a=format_number(alpha, 2),
            p=f"{power * 100:.1f}",
        )
        stat = power
        stat_name = "power"
    else:
        verdict = M(
            "With {n} {nl} and {p}% power, the smallest effect you can reliably detect is {e}.",
            "Dengan {n} {nl_id} dan daya uji {p}%, pengaruh terkecil yang bisa dideteksi dengan andal adalah {e_id}.",
            n=int(round(n)),
            nl=n_label[0],
            nl_id=n_label[1],
            p=round(power * 100),
            e=es_txt,
            e_id=es_txt_id,
        )
        stat = es
        stat_name = es_name
    low = solved == "power" and power < 0.8
    return make_result(
        key=key,
        name=name,
        checks=checks,
        verdict=verdict,
        meaning=M(
            "Power is the chance of finding the effect if it really is this large. 80% is the usual minimum "
            "(Cohen, 1988), so 1 in 5 real effects would still be missed.",
            "Daya uji adalah peluang menemukan pengaruh bila pengaruh itu memang sebesar ini. 80% adalah batas "
            "minimum yang umum (Cohen, 1988), jadi 1 dari 5 pengaruh nyata masih bisa terlewat.",
        ),
        next_step=(
            M(
                "Power is below 80%: collect more data if you can, or report the study as underpowered for effects "
                "this small.",
                "Daya uji di bawah 80%: tambah data jika bisa, atau laporkan bahwa penelitian kurang daya uji untuk "
                "pengaruh sekecil ini.",
            )
            if low
            else M(
                "Base the effect size on earlier studies or the smallest effect that would matter, not on your own "
                "result, and report this calculation in your methods.",
                "Dasarkan ukuran pengaruh pada penelitian sebelumnya atau pengaruh terkecil yang berarti, bukan hasil "
                "Anda sendiri, dan laporkan perhitungan ini di bagian metode.",
            )
        ),
        statistic=stat,
        problem=True if low else None,
        mark_text="" if low else "[->]",
        statistic_name=stat_name,
        outcome=solved,
        details={**details, "effect_size": es, "n": n, "power": power, "alpha": alpha, "solved": solved},
    )


def power_ttest(
    d: float | None = None,
    n: float | None = None,
    power: float | None = None,
    *,
    alpha: float = 0.05,
    kind: str = "two_sample",
    alternative: str = "two-sided",
    ratio: float = 1.0,
) -> MsgResult:
    """Power or sample size for a t test (as R's pwr.t.test and G*Power).

    Parameters
    ----------
    d : float
        Cohen's d: the difference in means divided by the standard deviation (0.2 small, 0.5 medium,
        0.8 large).
    n : float
        For ``kind="two_sample"`` the size of the first group (the second is ``n * ratio``); otherwise the
        number of people (one-sample) or pairs (paired).
    power : float
    kind : {"two_sample", "one_sample", "paired"}
    alternative : {"two-sided", "larger", "smaller"}
    ratio : float, default 1.0
        Size of group 2 relative to group 1 (two-sample only).
    """
    from statsmodels.stats.power import TTestIndPower, TTestPower

    if kind not in ("two_sample", "one_sample", "paired"):
        raise ValueError("kind must be 'two_sample', 'one_sample' or 'paired'.")
    if alternative not in ("two-sided", "larger", "smaller"):
        raise ValueError("alternative must be 'two-sided', 'larger' or 'smaller'.")
    _check(alpha, power, n, d, 2)
    if kind == "two_sample":
        engine = TTestIndPower()
        kw = {"ratio": ratio, "alternative": alternative}
        label = (
            ("people per group", "orang per kelompok")
            if ratio == 1
            else ("people in group 1", "orang di kelompok 1")
        )
    else:
        engine = TTestPower()
        kw = {"alternative": alternative}
        label = ("pairs", "pasangan") if kind == "paired" else ("people", "orang")
    eff = d
    if d is None:
        eff = (
            engine.solve_power(effect_size=None, nobs1=n, alpha=alpha, power=power, **kw)
            if kind == "two_sample"
            else engine.solve_power(effect_size=None, nobs=n, alpha=alpha, power=power, **kw)
        )
        solved = "effect"
    elif n is None:
        n = (
            engine.solve_power(effect_size=d, nobs1=None, alpha=alpha, power=power, **kw)
            if kind == "two_sample"
            else engine.solve_power(effect_size=d, nobs=None, alpha=alpha, power=power, **kw)
        )
        solved = "n"
    else:
        power = (
            engine.power(effect_size=d, nobs1=n, alpha=alpha, **kw)
            if kind == "two_sample"
            else engine.power(effect_size=d, nobs=n, alpha=alpha, **kw)
        )
        solved = "power"
    eff, n, power = float(np.ravel(eff)[0]), float(np.ravel(n)[0]), float(np.ravel(power)[0])
    return _result(
        "power_ttest",
        M("Power for a t test", "Daya uji untuk uji t"),
        M(
            "Power and sample size for comparing means.",
            "Daya uji dan ukuran sampel untuk membandingkan rata-rata.",
        ),
        solved,
        eff,
        "d",
        "d",
        n,
        label,
        power,
        alpha,
        {"kind": kind, "alternative": alternative, "ratio": ratio},
    )


def power_anova(
    f: float | None = None,
    n: float | None = None,
    power: float | None = None,
    *,
    groups: int,
    alpha: float = 0.05,
) -> MsgResult:
    """Power or sample size for a one-way ANOVA with equal groups (as R's pwr.anova.test).

    ``f`` is Cohen's f (0.10 small, 0.25 medium, 0.40 large); ``n`` is the number of people per group.
    """
    if groups < 2:
        raise ValueError("ANOVA needs at least 2 groups.")
    _check(alpha, power, n, f, 2)

    def pw(es, nn):
        lam = groups * nn * es * es
        df1, df2 = groups - 1, (nn - 1) * groups
        crit = stats.f.isf(alpha, df1, df2)
        return float(stats.ncf.sf(crit, df1, df2, lam))

    f, n, power, solved = _three_way(pw, f, n, power, 10.0, 2 + 1e-9, 1e5)
    return _result(
        "power_anova",
        M("Power for a one-way ANOVA", "Daya uji untuk ANOVA satu arah"),
        M(
            "Power and sample size for comparing the means of {k} groups.",
            "Daya uji dan ukuran sampel untuk membandingkan rata-rata {k} kelompok.",
            k=groups,
        ),
        solved,
        float(f),
        "f",
        "f",
        float(n),
        ("people per group", "orang per kelompok"),
        float(power),
        alpha,
        {"groups": groups},
    )


def power_regression(
    f2: float | None = None,
    n: float | None = None,
    power: float | None = None,
    *,
    predictors: int,
    tested: int | None = None,
    alpha: float = 0.05,
) -> MsgResult:
    """Power or sample size for a multiple regression F test (as G*Power, and R's pwr.f2.test for the whole model).

    The noncentrality is f2 times the total sample size, as in G*Power (Faul et al., 2009). For the whole
    model this equals R's pwr.f2.test; when only some predictors are tested, pwr.f2.test uses
    f2 * (u + v + 1) instead, which gives slightly lower power.

    Parameters
    ----------
    f2 : float
        Cohen's f2 = R2 / (1 - R2) for the whole model, or the R2 change over (1 - R2 full) for a set of
        predictors (0.02 small, 0.15 medium, 0.35 large).
    n : float
        Total sample size.
    predictors : int
        Number of predictors in the full model.
    tested : int, optional
        Number of predictors being tested (default: all of them).
    """
    u = int(tested if tested is not None else predictors)
    if predictors < 1 or u < 1 or u > predictors:
        raise ValueError("predictors must be 1 or more, and tested between 1 and predictors.")
    _check(alpha, power, n, f2, predictors + 2)

    def pw(es, nn):
        v = nn - predictors - 1
        crit = stats.f.isf(alpha, u, v)
        return float(stats.ncf.sf(crit, u, v, es * nn))

    f2, n, power, solved = _three_way(pw, f2, n, power, 50.0, predictors + 2 + 1e-9, 1e6)
    return _result(
        "power_regression",
        M("Power for a regression F test", "Daya uji untuk uji F regresi"),
        M(
            "Power and sample size for testing {u} of {p} predictors in a regression.",
            "Daya uji dan ukuran sampel untuk menguji {u} dari {p} prediktor dalam regresi.",
            u=u,
            p=predictors,
        ),
        solved,
        float(f2),
        "f2",
        "f2",
        float(n),
        ("people in total", "orang secara total"),
        float(power),
        alpha,
        {"predictors": predictors, "tested": u},
    )


def power_correlation(
    r: float | None = None, n: float | None = None, power: float | None = None, *, alpha: float = 0.05
) -> MsgResult:
    """Power or sample size for testing a correlation against zero, two-sided (same formula as R's pwr.r.test)."""
    _check(alpha, power, n, None if r is None else abs(r), 4)
    if r is not None and abs(r) >= 1:
        raise ValueError("r must be between -1 and 1.")

    def pw(rr, nn):
        tcrit = stats.t.isf(alpha / 2, nn - 2)
        rc = math.sqrt(tcrit**2 / (tcrit**2 + nn - 2))
        zr = math.atanh(rr) + rr / (2 * (nn - 1))
        zrc = math.atanh(rc)
        return float(
            stats.norm.cdf((zr - zrc) * math.sqrt(nn - 3)) + stats.norm.cdf((-zr - zrc) * math.sqrt(nn - 3))
        )

    rr, n, power, solved = _three_way(pw, None if r is None else abs(r), n, power, 0.999999, 4 + 1e-9, 1e7)
    return _result(
        "power_correlation",
        M("Power for a correlation", "Daya uji untuk korelasi"),
        M(
            "Power and sample size for testing whether a correlation differs from zero.",
            "Daya uji dan ukuran sampel untuk menguji apakah korelasi berbeda dari nol.",
        ),
        solved,
        float(rr),
        "r",
        "r",
        float(n),
        ("people", "orang"),
        float(power),
        alpha,
        {},
    )


def power_chisq(
    w: float | None = None,
    n: float | None = None,
    power: float | None = None,
    *,
    df: int,
    alpha: float = 0.05,
) -> MsgResult:
    """Power or sample size for a chi-square test (as R's pwr.chisq.test). ``w`` is Cohen's w."""
    if df < 1:
        raise ValueError("df must be 1 or more.")
    _check(alpha, power, n, w, 2)
    crit = stats.chi2.isf(alpha, df)

    def pw(es, nn):
        return float(stats.ncx2.sf(crit, df, nn * es * es))

    w, n, power, solved = _three_way(pw, w, n, power, 10.0, 2.0, 1e7)
    return _result(
        "power_chisq",
        M("Power for a chi-square test", "Daya uji untuk uji chi-square"),
        M(
            "Power and sample size for a chi-square test with {df} degree(s) of freedom.",
            "Daya uji dan ukuran sampel untuk uji chi-square dengan derajat bebas {df}.",
            df=df,
        ),
        solved,
        float(w),
        "w",
        "w",
        float(n),
        ("people in total", "orang secara total"),
        float(power),
        alpha,
        {"df": df},
    )
