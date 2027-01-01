"""Life insurance and annuities: present values, premiums, reserves and pensions (added in 0.5.0).

One call each, with any life table (a result of :func:`plainmetrics.life_table`, or a table with
age and qx or lx):

- :func:`annuity` - the value today of payments made while a person is alive (life annuity).
- :func:`life_insurance` - the value today of a payment on death (whole life, term), on survival
  (pure endowment), or either (endowment).
- :func:`net_premium` - the fair level yearly premium (equivalence principle).
- :func:`policy_reserve` - the money an insurer must hold for each policy, year by year.
- :func:`pension_value` - the value of a pension from retirement and the yearly saving it needs.

The numbers match R's lifecontingencies (axn, Axn, AExn, Exn, premium, reserve) and the
Illustrative Life Table at 6% in Bowers et al., *Actuarial Mathematics* (1997): 1000 A_50 = 249.05,
a-due_50 = 13.2668; see ``tests/test_life_insurance.py`` and ``tests/reference/life_insurance.R``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ._advice_core import Msg
from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct
from .mortality import _table_arrays, _whole

__all__ = ["annuity", "life_insurance", "net_premium", "policy_reserve", "pension_value"]

add_columns(
    {
        "year": "tahun",
        "age": "umur",
        "survival": "peluang_hidup",
        "discount": "faktor_diskon",
        "payment": "pembayaran",
        "expected_pv": "nilai_kini_harapan",
        "death_probability": "peluang_meninggal",
        "maturity_probability": "peluang_jatuh_tempo",
        "policy_year": "tahun_polis",
        "reserve": "cadangan",
        "retrospective": "retrospektif",
    }
)

_KINDS = ("whole", "term", "endowment", "pure_endowment")
_TIMINGS = ("year_end", "continuous")
#: Below this survival chance from the issue age the retrospective reserve is not shown (it divides by it).
_RETRO_MIN = 1e-6


# --------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------


def _interest(rate: Any, func: str) -> float:
    if isinstance(rate, bool) or not isinstance(rate, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: rate must be a number, such as 0.06 for 6% a year.")
    i = float(rate)
    if not math.isfinite(i):
        raise ValueError(f"{func}: rate must be a finite number, such as 0.06.")
    if i > 1:
        raise ValueError(f"{func}: rate is a decimal: write 0.06 for 6% a year (you gave {rate!r}).")
    if i <= -0.5:
        raise ValueError(f"{func}: rate must be above -0.5 (-50% a year); you gave {rate!r}.")
    return i


def _amount(x: Any, func: str, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: {what} must be a number.")
    v = float(x)
    if not math.isfinite(v) or v <= 0 or v > 1e15:
        raise ValueError(f"{func}: {what} must be a positive amount (at most 1e15); got {x!r}.")
    return v


def _setup(table: Any, age: Any, rate: Any, func: str) -> tuple[np.ndarray, float, int, np.ndarray]:
    """Survival p_k = l(x+k)/l(x) for k = 0..N (p_N = 0), the rate, the age and the table's ages."""
    ages, lx = _table_arrays(table, func)
    x = _whole(age, func, "age", int(ages[0]), int(ages[-1]))
    i = _interest(rate, func)
    start = x - int(ages[0])
    p = np.append(lx[start:], 0.0) / lx[start]
    return p, i, x, ages


def _pk(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """k-year survival, 0 beyond the end of the table."""
    return np.asarray(p[np.minimum(k, len(p) - 1)], dtype=float)


def _v(i: float, k: np.ndarray | float) -> np.ndarray:
    return np.asarray((1.0 + i) ** (-np.asarray(k, dtype=float)), dtype=float)


def _due(p: np.ndarray, i: float, u: int, n: int) -> float:
    """Yearly life annuity-due of 1 for n years, starting after u years."""
    k = np.arange(u, u + n)
    return float(np.sum(_v(i, k) * _pk(p, k)))


def _endow(p: np.ndarray, i: float, t: int) -> float:
    """Pure endowment tEx = v^t tpx."""
    return float(_v(i, t) * _pk(p, np.array([t]))[0])


def _term(p: np.ndarray, i: float, u: int, n: int) -> float:
    """Term insurance of 1 paid at the end of the year of death, for years u+1..u+n."""
    k = np.arange(u, u + n)
    return float(np.sum(_v(i, k + 1) * (_pk(p, k) - _pk(p, k + 1))))


def _ratio(i: float) -> float:
    """i / delta: turns year-end death benefits into benefits paid at the moment of death (UDD)."""
    return 1.0 if abs(i) < 1e-12 else i / math.log1p(i)


def _alpha_beta(i: float, m: int) -> tuple[float, float]:
    """alpha(m) and beta(m) of the UDD m-thly annuity: a(m) = alpha a - beta (1 - nEx)."""
    if abs(i) < 1e-12:
        return 1.0, (m - 1) / (2 * m)
    d = i / (1 + i)
    im = m * ((1 + i) ** (1 / m) - 1)
    dm = m * (1 - (1 + i) ** (-1 / m))
    return i * d / (im * dm), (i - im) / (im * dm)


def _mu(p: np.ndarray, k: int) -> float:
    """Force of mortality at age x+k from one-year survival: -(log p_{y-1} + log p_y)/2 (DHW 5.11)."""
    logs = []
    for j in (k - 1, k):
        if 0 <= j < len(p) - 1 and p[j] > 0:
            one = p[j + 1] / p[j]
            if one > 0:
                logs.append(math.log(one))
    return -sum(logs) / len(logs) if logs else float("nan")


def _mu_at_start(p: np.ndarray, k: int, below: float | None) -> float:
    """As _mu, also using the year of age just below age x when the table has it."""
    if k == 0 and below is not None and below > 0:
        logs = [math.log(below)]
        if p[1] > 0:
            logs.append(math.log(p[1]))
        return -sum(logs) / len(logs)
    return _mu(p, k)


def _annuity_factor(
    p: np.ndarray,
    i: float,
    u: int,
    n: int,
    timing: str,
    m: int,
    method: str,
    below: float | None,
) -> float:
    """Value of 1 a year (paid m times a year in parts of 1/m) for n years after u years."""
    eu, eun = _endow(p, i, u), _endow(p, i, u + n)
    if m == 1:
        return _due(p, i, u, n) if timing == "due" else _due(p, i, u + 1, n)
    base = _due(p, i, u, n)
    if method == "udd":
        alpha, beta = _alpha_beta(i, m)
        due = alpha * base - beta * (eu - eun)
    else:
        delta = math.log1p(i)
        c1 = (m - 1) / (2 * m)
        c2 = (m * m - 1) / (12 * m * m)

        def term(e: float, k: int) -> float:
            return e * (delta + _mu_at_start(p, k, below)) if e > 0 else 0.0

        due = base - c1 * (eu - eun) - c2 * (term(eu, u) - term(eun, u + n))
    return due if timing == "due" else due - (eu - eun) / m


def _below(table: Any, x: int, func: str) -> float | None:
    """One-year survival from age x - 1 (for the Woolhouse force of mortality), if the table has it."""
    ages, lx = _table_arrays(table, func)
    j = x - 1 - int(ages[0])
    return float(lx[j + 1] / lx[j]) if j >= 0 else None


def _kind(kind: Any, func: str) -> str:
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError(f"{func}: kind must be one of {', '.join(_KINDS)}.")
    return kind


def _timing(timing: Any, func: str) -> str:
    if not isinstance(timing, str) or timing not in _TIMINGS:
        raise ValueError(f"{func}: timing must be 'year_end' (end of the year of death) or 'continuous'.")
    return timing


def _cover(kind: str, term: Any, p: np.ndarray, x: int, func: str) -> int:
    """The number of years the policy covers (it must end at an age in the table)."""
    n_max = len(p) - 1
    if kind == "whole":
        if term is not None:
            raise ValueError(f"{func}: a whole-life policy has no term; leave term out or use kind='term'.")
        return n_max
    if term is None:
        raise ValueError(f"{func}: kind='{kind}' needs a term in years, for example term=20.")
    n = _whole(term, func, "term", 1, 200)
    if n >= n_max:
        raise ValueError(
            f"{func}: a {n}-year policy would end at age {x + n}, after the end of the table (its last age is "
            f"{x + n_max - 1}); use a term of at most {n_max - 1} years or kind='whole'."
            if n_max > 1
            else f"{func}: age {x} is the last age in the table, so only kind='whole' is possible there."
        )
    return n


def _unit_value(p: np.ndarray, i: float, kind: str, n: int, timing: str) -> tuple[float, float, float]:
    """(death part, survival part, total) of the value of 1."""
    death = (
        _term(p, i, 0, n) * (_ratio(i) if timing == "continuous" else 1.0)
        if kind != "pure_endowment"
        else 0.0
    )
    surv = _endow(p, i, n) if kind in ("endowment", "pure_endowment") else 0.0
    return death, surv, death + surv


def _kind_msg(kind: str, n: int) -> Msg:
    return {
        "whole": M("whole-life policy", "polis seumur hidup"),
        "term": M("{n}-year term policy", "polis berjangka {n} tahun", n=n),
        "endowment": M("{n}-year endowment policy", "polis dwiguna {n} tahun", n=n),
        "pure_endowment": M("{n}-year pure endowment", "dwiguna murni {n} tahun", n=n),
    }[kind]


def _when_msg(kind: str, n: int, x: int, timing: str) -> Msg:
    death = (
        M("at the moment of death", "saat meninggal")
        if timing == "continuous"
        else M("at the end of the year of death", "di akhir tahun kematian")
    )
    if kind == "whole":
        return death
    if kind == "term":
        return M("{d} if death comes within {n} years", "{d} jika meninggal dalam {n} tahun", d=death, n=n)
    if kind == "endowment":
        return M(
            "{d} if death comes within {n} years, or at age {a} if alive",
            "{d} jika meninggal dalam {n} tahun, atau pada umur {a} jika masih hidup",
            d=death,
            n=n,
            a=x + n,
        )
    return M("at age {a} if alive", "pada umur {a} jika masih hidup", a=x + n)


def _flows(p: np.ndarray, i: float, x: int, kind: str, n: int, timing: str, benefit: float) -> pd.DataFrame:
    k = np.arange(0, n)
    death = _pk(p, k) - _pk(p, k + 1) if kind != "pure_endowment" else np.zeros(n)
    mature = np.zeros(n)
    if kind in ("endowment", "pure_endowment"):
        mature[-1] = _pk(p, np.array([n]))[0]
    disc = _v(i, k + 1)
    factor = _ratio(i) if timing == "continuous" else 1.0
    return pd.DataFrame(
        {
            "year": k + 1,
            "age": x + k,
            "death_probability": death,
            "maturity_probability": mature,
            "discount": disc,
            "expected_pv": benefit * disc * (death * factor + mature),
        }
    )


def _bars(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["cash_flows"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.bar(tab["year"], tab["expected_pv"], color="#2563eb", **kwargs)
    ax.set_xlabel("year")
    ax.set_ylabel("expected present value")
    ax.set_title("What each year adds to the value today")
    return ax


# --------------------------------------------------------------------------------------------
# Annuities
# --------------------------------------------------------------------------------------------


def annuity(
    table: Any,
    age: int,
    rate: float,
    term: int | None = None,
    deferral: int = 0,
    timing: str = "due",
    frequency: int = 1,
    payment: float = 1,
    *,
    method: str = "udd",
) -> CalcResult:
    """The value today of payments made while a person is alive (actuarial present value).

    Parameters
    ----------
    table : CalcResult or DataFrame
        A result of :func:`plainmetrics.life_table`, or a table with age and qx (or lx).
    age : int
        The person's age now (a whole age in the table).
    rate : float
        Yearly interest rate as a decimal (0.06 = 6%).
    term : int, optional
        Number of years of payments; left out, payments go on for life.
    deferral : int, default 0
        Years to wait before payments start (a deferred annuity).
    timing : {"due", "immediate"}, default "due"
        ``"due"`` pays at the start of each period, ``"immediate"`` at the end.
    frequency : int, default 1
        Payments per year (12 = monthly); each is payment / frequency.
    payment : float, default 1
        The amount paid per year.
    method : {"udd", "woolhouse"}, default "udd"
        For frequency above 1: ``"udd"`` assumes deaths spread evenly in each year (the exact
        value under that assumption, a(m) = alpha(m) a - beta(m) (1 - nEx)); ``"woolhouse"`` is the
        three-term Woolhouse formula.

    Returns
    -------
    CalcResult
        ``values["apv"]`` is the value today and ``values["factor"]`` the value of 1 a year. With
        frequency 1 the ``cash_flows`` table shows each year's payment, survival chance and
        discount.

    Notes
    -----
    Yearly: a-due = sum of v^k kpx. UDD m-thly: alpha(m) = i d / (i(m) d(m)) and
    beta(m) = (i - i(m)) / (i(m) d(m)) (Bowers et al. 1997, section 5.4), the same as
    lifecontingencies' ``axn(k = m)``, which sums the payments with linear interpolation of lx.
    Woolhouse: a(m) = a - (m-1)/(2m)(E_u - E_u+n) - (m^2-1)/(12m^2)(E_u(delta + mu) - ...), with
    mu estimated as -(log p_{y-1} + log p_y)/2 (Dickson, Hardy & Waters 2013, 5.11), as
    lifecontingencies' ``axn(woolhouse = TRUE)``.

    Examples
    --------
    >>> from plainmetrics.life_insurance import annuity
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [60, 61, 62], "qx": [0.1, 0.2, 1.0]})
    >>> round(annuity(t, 60, 0.05).values["factor"], 4)
    2.5102
    """
    func = "annuity"
    p, i, x, ages = _setup(table, age, rate, func)
    u = _whole(deferral, func, "deferral", 0, 200)
    if not isinstance(timing, str) or timing not in ("due", "immediate"):
        raise ValueError(f"{func}: timing must be 'due' (start of each period) or 'immediate' (end).")
    m = _whole(frequency, func, "frequency", 1, 365)
    if not isinstance(method, str) or method not in ("udd", "woolhouse"):
        raise ValueError(f"{func}: method must be 'udd' or 'woolhouse'.")
    pay = _amount(payment, func, "payment")
    n_max = len(p) - 1
    if u >= n_max:
        raise ValueError(f"{func}: payments would start at age {x + u}, after the end of the table.")
    n = n_max - u if term is None else _whole(term, func, "term", 1, 200)
    below = _below(table, x, func) if (m > 1 and method == "woolhouse") else None
    factor = _annuity_factor(p, i, u, n, timing, m, method, below)
    if not math.isfinite(factor):
        raise ValueError(
            f"{func}: the Woolhouse formula needs the table to go on past age {x} (or to start before it); "
            "use method='udd'."
        )
    apv = pay * factor
    certain = float(np.sum(_v(i, np.arange(u, u + n) + (0 if timing == "due" else 1)))) if m == 1 else None
    tables: dict[str, pd.DataFrame] = {}
    if m == 1:
        k = np.arange(u, u + n) + (0 if timing == "due" else 1)
        surv = _pk(p, k)
        disc = _v(i, k)
        tables["cash_flows"] = pd.DataFrame(
            {
                "year": k,
                "age": x + k,
                "payment": np.full(len(k), pay),
                "survival": surv,
                "discount": disc,
                "expected_pv": pay * surv * disc,
            }
        )
    freq_words = {
        1: M("once a year", "setahun sekali"),
        2: M("twice a year", "dua kali setahun"),
        4: M("every quarter", "tiap kuartal"),
        12: M("every month", "tiap bulan"),
    }.get(m, M("{m} times a year", "{m} kali setahun", m=m))
    when = (
        M("at the start of each period", "di awal tiap periode")
        if timing == "due"
        else M("at the end of each period", "di akhir tiap periode")
    )
    how_long = (
        M("for life", "seumur hidup")
        if term is None
        else M("for up to {n} years", "paling lama {n} tahun", n=n)
    )
    wait = M(", starting in {u} years", ", mulai {u} tahun lagi", u=u) if u else M("", "")
    if certain is not None and term is not None:
        compare = M(
            " Paid for sure for {n} years (no survival needed) it would be worth {c}; the chance of dying first makes "
            "it cheaper.",
            " Jika dibayar pasti selama {n} tahun (tanpa syarat hidup), nilainya {c}; peluang meninggal lebih dulu "
            "membuatnya lebih murah.",
            n=n,
            c=money(pay * certain),
        )
    else:
        compare = M("", "")
    return calc(
        name=M("Life annuity", "Anuitas hidup"),
        key="annuity",
        works_out=M(
            "What a stream of payments made only while a person is alive is worth today.",
            "Berapa nilai hari ini dari rangkaian pembayaran yang dibayar hanya selama seseorang masih hidup.",
        ),
        answer=M(
            "Paying {pay} a year ({freq}, {when}) to a person aged {x} {how}{wait} is worth {apv} today at {r} "
            "interest.",
            "Membayar {pay} per tahun ({freq}, {when}) kepada orang berumur {x} {how}{wait} bernilai {apv} hari ini "
            "dengan bunga {r}.",
            pay=money(pay),
            freq=freq_words,
            when=when,
            x=x,
            how=how_long,
            wait=wait,
            apv=money(apv),
            r=pct(i, 2),
        ),
        meaning=M(
            "This is the actuarial present value: each payment is discounted for interest and multiplied by the "
            "chance that the person is alive to receive it. Per 1 a year the value is {f} (an annuity factor).{cmp}",
            "Ini adalah nilai kini aktuaria: setiap pembayaran didiskon dengan bunga dan dikalikan peluang orang itu "
            "masih hidup untuk menerimanya. Untuk 1 per tahun nilainya {f} (faktor anuitas).{cmp}",
            f=num(factor, 4),
            cmp=compare,
        ),
        next_step=M(
            "To price a pension, use pm.pension_value; for insurance paid on death use pm.life_insurance, and for "
            "the yearly premium pm.net_premium. result.plot() shows what each year adds.",
            "Untuk menghitung pensiun, gunakan pm.pension_value; untuk asuransi yang dibayar saat meninggal gunakan "
            "pm.life_insurance, dan untuk premi tahunan pm.net_premium. result.plot() menampilkan sumbangan tiap "
            "tahun.",
        ),
        figures=[
            Figure(M("value today", "nilai hari ini"), apv, money(apv)),
            Figure(M("annuity factor", "faktor anuitas"), factor, num(factor, 4)),
        ],
        tables=tables,
        table_titles={
            "cash_flows": M("Payments, survival and discount", "Pembayaran, peluang hidup dan diskon")
        },
        values={
            "apv": apv,
            "factor": factor,
            "age": x,
            "rate": i,
            "term": n,
            "deferral": u,
            "timing": timing,
            "frequency": m,
            "method": method,
        },
        plotter=_bars if m == 1 else None,
    )


# --------------------------------------------------------------------------------------------
# Insurance, premiums and reserves
# --------------------------------------------------------------------------------------------


def life_insurance(
    table: Any,
    age: int,
    rate: float,
    kind: str = "whole",
    term: int | None = None,
    benefit: float = 1,
    *,
    timing: str = "year_end",
) -> CalcResult:
    """The value today (single premium) of a payment on death, on survival, or either.

    Parameters
    ----------
    table : CalcResult or DataFrame
        A result of :func:`plainmetrics.life_table`, or a table with age and qx (or lx).
    age : int
        The insured person's age now.
    rate : float
        Yearly interest rate as a decimal (0.06 = 6%).
    kind : {"whole", "term", "endowment", "pure_endowment"}, default "whole"
        ``"whole"`` pays on death whenever it comes; ``"term"`` only on death within ``term``
        years; ``"pure_endowment"`` only if alive after ``term`` years; ``"endowment"`` pays
        either way (death within the term or survival to its end).
    term : int, optional
        The number of years (needed for every kind except whole).
    benefit : float, default 1
        The amount paid.
    timing : {"year_end", "continuous"}, default "year_end"
        When the death benefit is paid: at the end of the year of death, or at the moment of death
        (approximated as i/delta times the year-end value, which assumes deaths spread evenly in
        each year).

    Returns
    -------
    CalcResult
        ``values["apv"]`` is the value today, ``values["per_unit"]`` the value of 1 (A).

    Notes
    -----
    A = sum of v^(k+1) k|qx over the years covered; nEx = v^n npx; endowment = term + nEx. These
    are lifecontingencies' ``Axn``, ``Exn`` and ``AExn``; ``Axn(k = Inf)`` gives the continuous
    version (Bowers et al. 1997, chapter 4).

    Examples
    --------
    >>> from plainmetrics.life_insurance import life_insurance
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [60, 61, 62], "qx": [0.1, 0.2, 1.0]})
    >>> round(life_insurance(t, 60, 0.05).values["per_unit"], 4)
    0.8805
    """
    func = "life_insurance"
    p, i, x, ages = _setup(table, age, rate, func)
    kd = _kind(kind, func)
    tm = _timing(timing, func)
    b = _amount(benefit, func, "benefit")
    n = _cover(kd, term, p, x, func)
    death, surv, unit = _unit_value(p, i, kd, n, tm)
    apv = b * unit
    flows = _flows(p, i, x, kd, n, tm, b)
    parts = (
        M(
            " Of this, {d} pays for the death benefit and {s} for the payment on survival.",
            " Dari jumlah ini, {d} untuk manfaat kematian dan {s} untuk pembayaran saat hidup.",
            d=money(b * death),
            s=money(b * surv),
        )
        if kd == "endowment"
        else M("", "")
    )
    return calc(
        name=M("Life insurance value", "Nilai asuransi jiwa"),
        key="life_insurance",
        works_out=M(
            "What a promise to pay on death (or on survival) is worth today: the fair single premium.",
            "Berapa nilai hari ini dari janji membayar saat meninggal (atau saat hidup): premi tunggal yang adil.",
        ),
        answer=M(
            "A {x}-year-old's {kind} paying {b} {when} is worth {apv} today at {r} interest.",
            "Bagi orang berumur {x}, {kind} yang membayar {b} {when} bernilai {apv} hari ini dengan bunga {r}.",
            x=x,
            kind=_kind_msg(kd, n),
            b=money(b),
            when=_when_msg(kd, n, x, tm),
            apv=money(apv),
            r=pct(i, 2),
        ),
        meaning=M(
            "This is the single premium: paid once now, it covers the expected cost exactly on average. Per 1 of "
            "benefit it is {a} (actuaries write it as A). It is far below {b} because the payment lies years ahead "
            "and is discounted for interest, and it may never be paid.{parts}",
            "Ini adalah premi tunggal: dibayar sekali sekarang, ia tepat menutup biaya harapan secara rata-rata. "
            "Untuk manfaat 1 nilainya {a} (aktuaris menulisnya A). Nilainya jauh di bawah {b} karena pembayaran "
            "terjadi bertahun-tahun lagi dan didiskon dengan bunga, dan mungkin tidak pernah dibayar.{parts}",
            a=num(unit, 5),
            b=money(b),
            parts=parts,
        ),
        next_step=M(
            "For the yearly premium use pm.net_premium with the same arguments; for the money the insurer must hold "
            "each year use pm.policy_reserve. result.plot() shows what each year adds.",
            "Untuk premi tahunan gunakan pm.net_premium dengan argumen yang sama; untuk dana yang harus disimpan "
            "perusahaan asuransi tiap tahun gunakan pm.policy_reserve. result.plot() menampilkan sumbangan tiap "
            "tahun.",
        ),
        figures=[
            Figure(M("value today", "nilai hari ini"), apv, money(apv)),
            Figure(M("per 1 of benefit (A)", "per 1 manfaat (A)"), unit, num(unit, 5)),
        ],
        tables={"cash_flows": flows},
        table_titles={
            "cash_flows": M("Benefit chances and discount by year", "Peluang manfaat dan diskon per tahun")
        },
        values={
            "apv": apv,
            "per_unit": unit,
            "death_part": death,
            "survival_part": surv,
            "age": x,
            "rate": i,
            "kind": kd,
            "term": n,
            "benefit": b,
            "timing": tm,
        },
        plotter=_bars,
    )


def _premium(
    p: np.ndarray, i: float, kind: str, n: int, premium_term: Any, timing: str, benefit: float, func: str
) -> tuple[float, float, float, int]:
    """(yearly premium, value of benefits, premium annuity factor, premium term)."""
    if premium_term is None:
        mm = n
    else:
        mm = _whole(premium_term, func, "premium_term", 1, 200)
        if mm > n:
            raise ValueError(f"{func}: premium_term ({mm}) cannot be longer than the cover ({n} years).")
    _, _, unit = _unit_value(p, i, kind, n, timing)
    adue = _due(p, i, 0, mm)
    return benefit * unit / adue, benefit * unit, adue, mm


def net_premium(
    table: Any,
    age: int,
    rate: float,
    kind: str = "whole",
    term: int | None = None,
    premium_term: int | None = None,
    benefit: float = 1,
    *,
    timing: str = "year_end",
) -> CalcResult:
    """The fair level yearly premium by the equivalence principle.

    Parameters
    ----------
    table, age, rate, kind, term, benefit, timing
        As in :func:`life_insurance`.
    premium_term : int, optional
        Years of premiums (paid at the start of each year while alive). Left out: the whole
        cover (for life with kind="whole").

    Returns
    -------
    CalcResult
        ``values["premium"]`` is the yearly premium; ``values["single_premium"]`` the value of
        the benefits today.

    Notes
    -----
    Equivalence principle: value of premiums = value of benefits, so P = benefit x A / a-due over
    the premium term (Bowers et al. 1997, chapter 6). Matches lifecontingencies' ``premium()``.

    Examples
    --------
    >>> from plainmetrics.life_insurance import net_premium
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [60, 61, 62], "qx": [0.1, 0.2, 1.0]})
    >>> round(net_premium(t, 60, 0.05, benefit=1000).values["premium"], 2)
    350.75
    """
    func = "net_premium"
    p, i, x, ages = _setup(table, age, rate, func)
    kd = _kind(kind, func)
    tm = _timing(timing, func)
    b = _amount(benefit, func, "benefit")
    n = _cover(kd, term, p, x, func)
    prem, single, adue, mm = _premium(p, i, kd, n, premium_term, tm, b, func)
    years = (
        M("for life", "seumur hidup")
        if kd == "whole" and mm == n
        else M("for up to {m} years", "paling lama {m} tahun", m=mm)
    )
    return calc(
        name=M("Net premium", "Premi bersih"),
        key="net_premium",
        works_out=M(
            "The fair yearly premium: the level amount that, paid while alive, matches the value of the benefits.",
            "Premi tahunan yang adil: jumlah tetap yang, dibayar selama hidup, sama dengan nilai manfaatnya.",
        ),
        answer=M(
            "A {x}-year-old's {kind} paying {b} is worth {single} today; the fair yearly premium is {p} while alive, "
            "paid at the start of each year {years}.",
            "Bagi orang berumur {x}, {kind} yang membayar {b} bernilai {single} hari ini; premi tahunan yang adil "
            "adalah {p} selama hidup, dibayar di awal tiap tahun {years}.",
            x=x,
            kind=_kind_msg(kd, n),
            b=money(b),
            single=money(single),
            p=money(prem),
            years=years,
        ),
        meaning=M(
            "The equivalence principle sets the value today of all expected premiums ({single}) equal to the value of "
            "the expected benefits. The premiums are worth {f} times one premium because they stop at death. This "
            "net premium has no costs or profit added (a gross premium would).",
            "Prinsip ekuivalensi menyamakan nilai hari ini dari semua premi harapan ({single}) dengan nilai manfaat "
            "harapan. Premi-premi itu bernilai {f} kali satu premi karena berhenti saat meninggal. Premi bersih ini "
            "belum ditambah biaya atau keuntungan (premi bruto menambahkannya).",
            single=money(single),
            f=num(adue, 4),
        ),
        next_step=M(
            "See how much the insurer must hold for this policy each year with pm.policy_reserve (same arguments).",
            "Lihat berapa dana yang harus disimpan perusahaan asuransi untuk polis ini tiap tahun dengan "
            "pm.policy_reserve (argumen yang sama).",
        ),
        figures=[
            Figure(M("yearly premium", "premi tahunan"), prem, money(prem)),
            Figure(M("single premium", "premi tunggal"), single, money(single)),
        ],
        values={
            "premium": prem,
            "single_premium": single,
            "premium_annuity": adue,
            "premium_term": mm,
            "age": x,
            "rate": i,
            "kind": kd,
            "term": n,
            "benefit": b,
            "timing": tm,
        },
    )


def _reserve_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["reserves"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tab["policy_year"], tab["reserve"], marker="o", markersize=3, color="#2563eb", **kwargs)
    ax.set_xlabel("policy year (t)")
    ax.set_ylabel("reserve per policy")
    ax.set_title("Net premium reserve at the end of each policy year")
    return ax


def policy_reserve(
    table: Any,
    age: int,
    rate: float,
    kind: str = "whole",
    term: int | None = None,
    premium_term: int | None = None,
    benefit: float = 1,
    *,
    timing: str = "year_end",
) -> CalcResult:
    """The net premium reserve of a policy at the end of each policy year (prospective).

    Parameters
    ----------
    table, age, rate, kind, term, premium_term, benefit, timing
        As in :func:`net_premium`.

    Returns
    -------
    CalcResult
        The ``reserves`` table has policy_year t, age, reserve (prospective) and retrospective
        (the same reserve worked out from the past, as a check). ``result.plot()`` draws it.

    Notes
    -----
    Prospective: tV = benefit x A(x+t, rest of cover) - P x a-due(x+t, rest of premium term).
    Retrospective: tV = [P x a-due(x, premiums paid so far) - benefit x A1(x, first t years)] / tEx.
    The two agree because the premium follows the equivalence principle (Bowers et al. 1997,
    chapter 8). The retrospective value divides by the survival chance tpx, so it is left blank
    (NaN) where tpx is below one in a million and the division would lose the computer's accuracy. The reserve at t is just before that year's premium; an endowment's reserve at the
    end equals the benefit. Matches lifecontingencies' ``reserve()``.

    Examples
    --------
    >>> from plainmetrics.life_insurance import policy_reserve
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [60, 61, 62], "qx": [0.1, 0.2, 1.0]})
    >>> res = policy_reserve(t, 60, 0.05, benefit=1000)
    >>> round(float(res.tables["reserves"]["reserve"][1]), 2)
    298.1
    """
    func = "policy_reserve"
    p, i, x, ages = _setup(table, age, rate, func)
    kd = _kind(kind, func)
    tm = _timing(timing, func)
    b = _amount(benefit, func, "benefit")
    n = _cover(kd, term, p, x, func)
    prem, single, _, mm = _premium(p, i, kd, n, premium_term, tm, b, func)
    last = n - 1 if kd == "whole" else n
    factor = _ratio(i) if tm == "continuous" else 1.0
    pro, retro = [], []
    for t in range(last + 1):
        pt = float(p[min(t, len(p) - 1)])
        k = np.arange(t, n)
        death = (
            float(np.sum(_v(i, k + 1 - t) * (_pk(p, k) - _pk(p, k + 1)))) / pt * factor
            if kd != "pure_endowment"
            else 0.0
        )
        surv = (
            float(_v(i, n - t) * _pk(p, np.array([n]))[0]) / pt
            if kd in ("endowment", "pure_endowment")
            else 0.0
        )
        kp = np.arange(t, mm)
        adue = float(np.sum(_v(i, kp - t) * _pk(p, kp))) / pt
        pro.append(b * (death + surv) - prem * adue)
        paid = _due(p, i, 0, min(t, mm))
        cost = _term(p, i, 0, t) * factor if kd != "pure_endowment" else 0.0
        # Dividing by a tiny survival chance loses the computer's accuracy, so the check is left blank there.
        retro.append((prem * paid - b * cost) / (float(_v(i, t)) * pt) if pt >= _RETRO_MIN else math.nan)
    tab = pd.DataFrame(
        {
            "policy_year": np.arange(last + 1),
            "age": x + np.arange(last + 1),
            "reserve": pro,
            "retrospective": retro,
        }
    )
    res = np.asarray(pro)
    top = int(np.argmax(res))
    blank = (
        M(
            " At the oldest ages, where fewer than 1 in a million of the starting group are still alive, the "
            "retrospective column is left blank because it cannot be worked out accurately there.",
            " Pada umur paling tua, saat kurang dari 1 dari sejuta orang kelompok awal masih hidup, kolom "
            "retrospektif dikosongkan karena tidak bisa dihitung dengan teliti di sana.",
        )
        if any(math.isnan(r) for r in retro)
        else M("", "")
    )
    at10 = (
        M(
            " After 10 years it is {v}.",
            " Setelah 10 tahun nilainya {v}.",
            v=money(float(res[10])),
        )
        if last >= 10
        else M("", "")
    )
    if top == last:
        shape = M(
            "the reserve starts at 0 and grows to {vend} at year {last}",
            "cadangan mulai dari 0 dan tumbuh menjadi {vend} pada tahun {last}",
            vend=money(float(res[-1])),
            last=last,
        )
    else:
        shape = M(
            "the reserve starts at 0, is largest in year {t} ({vmax}) and is {vend} at year {last}",
            "cadangan mulai dari 0, terbesar pada tahun {t} ({vmax}) dan bernilai {vend} pada tahun {last}",
            t=top,
            vmax=money(float(res[top])),
            vend=money(float(res[-1])),
            last=last,
        )
    return calc(
        name=M("Policy reserve", "Cadangan polis"),
        key="policy_reserve",
        works_out=M(
            "How much money the insurer must hold for each policy still in force, at the end of each policy year.",
            "Berapa dana yang harus disimpan perusahaan asuransi untuk tiap polis yang masih berlaku, di akhir tiap "
            "tahun polis.",
        ),
        answer=M(
            "For a {x}-year-old's {kind} paying {b} with a yearly premium of {p}, {shape}.{at10}",
            "Untuk {kind} orang berumur {x} yang membayar {b} dengan premi tahunan {p}, {shape}.{at10}",
            x=x,
            kind=_kind_msg(kd, n),
            b=money(b),
            p=money(prem),
            shape=shape,
            at10=at10,
        ),
        meaning=M(
            "Early on, the level premium is more than the risk of that year, and the extra builds up as the reserve; "
            "later, when the risk is higher, the reserve pays the difference. Worked out from the future (benefits "
            "still to come minus premiums still to come) or from the past (premiums received minus benefits paid, "
            "with interest) it gives the same amounts, as the retrospective column shows.{blank}",
            "Di awal, premi tetap lebih besar dari risiko tahun itu, dan kelebihannya menumpuk menjadi cadangan; "
            "kemudian, saat risiko lebih tinggi, cadangan menutup selisihnya. Dihitung dari masa depan (manfaat yang "
            "akan datang dikurangi premi yang akan datang) atau dari masa lalu (premi diterima dikurangi manfaat "
            "dibayar, dengan bunga) hasilnya sama, seperti terlihat di kolom retrospektif.{blank}",
            blank=blank,
        ),
        next_step=M(
            "result.plot() draws the reserve. Try other rates or tables (pm.life_table) to see how sensitive it is; "
            "a lower interest rate needs a bigger reserve.",
            "result.plot() menggambar cadangan. Coba suku bunga atau tabel lain (pm.life_table) untuk melihat "
            "kepekaannya; bunga yang lebih rendah butuh cadangan lebih besar.",
        ),
        figures=[
            Figure(M("yearly premium", "premi tahunan"), prem, money(prem)),
            Figure(M("largest reserve", "cadangan terbesar"), float(res[top]), money(float(res[top]))),
        ],
        tables={"reserves": tab},
        table_titles={
            "reserves": M("Reserve at the end of each policy year", "Cadangan di akhir tiap tahun polis")
        },
        values={
            "premium": prem,
            "single_premium": single,
            "reserves": res,
            "age": x,
            "rate": i,
            "kind": kd,
            "term": n,
            "premium_term": mm,
            "benefit": b,
        },
        plotter=_reserve_plot,
    )


# --------------------------------------------------------------------------------------------
# Pensions
# --------------------------------------------------------------------------------------------


def pension_value(
    table: Any,
    age: int,
    retirement_age: int,
    rate: float,
    annual_pension: float,
    *,
    frequency: int = 12,
    method: str = "udd",
) -> CalcResult:
    """The value of a life pension from retirement, and the level yearly saving that pays for it.

    Parameters
    ----------
    table : CalcResult or DataFrame
        A life table (see :func:`annuity`).
    age : int
        Age now.
    retirement_age : int
        Age when the pension starts (paid for life from then).
    rate : float
        Yearly interest rate as a decimal.
    annual_pension : float
        Pension per year.
    frequency : int, default 12
        Pension payments per year (12 = monthly, paid at the start of each month).
    method : {"udd", "woolhouse"}, default "udd"
        As in :func:`annuity`.

    Returns
    -------
    CalcResult
        ``values`` has ``lump_sum_at_retirement``, ``value_now`` and ``yearly_contribution``.

    Notes
    -----
    Value now = pension x deferred life annuity-due (frequency m) from retirement; lump sum at
    retirement = pension x a-due(m) at the retirement age; yearly contribution = value now /
    a-due(x : r - x), paid at the start of each year while alive. Contributions of members who die
    before retiring stay in the fund (no refund), salaries and pensions do not grow, and there are
    no costs: a simple textbook model (as lifecontingencies' ``premium(product = "annuity")``).

    Examples
    --------
    >>> from plainmetrics.life_insurance import pension_value
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [60, 61, 62, 63], "qx": [0.05, 0.1, 0.2, 1.0]})
    >>> round(pension_value(t, 60, 62, 0.05, 1000, frequency=1).values["lump_sum_at_retirement"], 2)
    1761.9
    """
    func = "pension_value"
    p, i, x, ages = _setup(table, age, rate, func)
    r = _whole(retirement_age, func, "retirement_age", 0, 200)
    if r <= x:
        raise ValueError(f"{func}: retirement_age must be after the age now ({x}).")
    if r > int(ages[-1]):
        raise ValueError(f"{func}: retirement_age must be an age in the table (at most {int(ages[-1])}).")
    pension = _amount(annual_pension, func, "annual_pension")
    m = _whole(frequency, func, "frequency", 1, 365)
    if not isinstance(method, str) or method not in ("udd", "woolhouse"):
        raise ValueError(f"{func}: method must be 'udd' or 'woolhouse'.")
    u = r - x
    n = len(p) - 1 - u
    below = _below(table, x, func) if (m > 1 and method == "woolhouse") else None
    deferred = _annuity_factor(p, i, u, n, "due", m, method, below)
    value_now = pension * deferred
    eu = _endow(p, i, u)
    lump = value_now / eu
    save = _due(p, i, 0, u)
    contribution = value_now / save
    reach = float(p[u])
    return calc(
        name=M("Pension value", "Nilai pensiun"),
        key="pension_value",
        works_out=M(
            "What a life pension from retirement is worth, and how much to save each year to pay for it.",
            "Berapa nilai pensiun seumur hidup sejak pensiun, dan berapa yang perlu ditabung tiap tahun untuk "
            "membiayainya.",
        ),
        answer=M(
            "To pay {pen} a year from age {r} for life, you need {lump} at retirement, which is worth {now} today. "
            "Saving {c} at the start of each year from age {x} until retirement (while alive) pays for it.",
            "Untuk membayar {pen} per tahun sejak umur {r} seumur hidup, dibutuhkan {lump} saat pensiun, yang bernilai "
            "{now} hari ini. Menabung {c} di awal tiap tahun sejak umur {x} sampai pensiun (selama hidup) cukup untuk "
            "membiayainya.",
            pen=money(pension),
            r=r,
            lump=money(lump),
            now=money(value_now),
            c=money(contribution),
            x=x,
        ),
        meaning=M(
            "The lump sum is a life annuity at age {r}: payments are discounted and weighted by the chance of being "
            "alive. The chance of reaching age {r} is {reach}; savings of members who die earlier stay in the "
            "fund, which keeps the yearly saving low. The model has no pay rises, no inflation and no costs, so a "
            "real plan needs more.",
            "Jumlah sekaligus itu adalah anuitas hidup pada umur {r}: pembayaran didiskon dan dibobot dengan peluang "
            "masih hidup. Orang ini punya peluang {reach} untuk mencapai umur {r}; tabungan anggota yang meninggal "
            "lebih dulu tetap di dana, sehingga tabungan tahunan tetap rendah. Model ini tanpa kenaikan gaji, inflasi "
            "dan biaya, jadi rencana nyata butuh lebih banyak.",
            r=r,
            reach=pct(reach, 1),
        ),
        next_step=M(
            "Try a lower interest rate or a longer-lived table to see the risk, and use pm.annuity for other payment "
            "patterns (term, deferral, timing).",
            "Coba bunga yang lebih rendah atau tabel dengan umur lebih panjang untuk melihat risikonya, dan gunakan "
            "pm.annuity untuk pola pembayaran lain (jangka, penundaan, waktu bayar).",
        ),
        figures=[
            Figure(M("lump sum at retirement", "dana saat pensiun"), lump, money(lump)),
            Figure(M("value today", "nilai hari ini"), value_now, money(value_now)),
            Figure(M("yearly contribution", "iuran tahunan"), contribution, money(contribution)),
        ],
        values={
            "lump_sum_at_retirement": lump,
            "value_now": value_now,
            "yearly_contribution": contribution,
            "chance_to_retire": reach,
            "age": x,
            "retirement_age": r,
            "rate": i,
            "frequency": m,
        },
    )
