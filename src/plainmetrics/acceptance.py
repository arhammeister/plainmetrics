"""Acceptance sampling plans and statistical tolerance intervals (added in 0.5.0).

- :func:`sampling_plan` - single or double attribute sampling plan: OC curve,
  producer's and consumer's risk, AOQ, AOQL and ATI.
- :func:`find_sampling_plan` - the smallest single plan (n, c) that meets an AQL and
  an LTPD with chosen risks.
- :func:`tolerance_interval` - an interval that holds a chosen share of all future
  values with chosen confidence (normal or distribution-free).

References: Montgomery, *Introduction to Statistical Quality Control* (8th ed.,
2019), ch. 15; Schilling & Neubauer, *Acceptance Sampling in Quality Control*
(3rd ed., 2017); Howe (1969) and Krishnamoorthy & Mathew, *Statistical
Tolerance Regions* (2009) for tolerance factors. One-sided normal factors are
exact (noncentral t); two-sided factors use Howe's method, as R's
``tolerance::normtol.int(method = "HE")``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, numbers, ops_report, probability

__all__ = ["sampling_plan", "find_sampling_plan", "tolerance_interval"]


def _whole(v: Any, name: str, low: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < low:
        raise ValueError(f"{name} must be a whole number of at least {low}; got {v!r}.")
    return int(v)


def _accept_single(p: np.ndarray, n: int, c: int, lot: int | None) -> np.ndarray:
    if lot is None:
        return np.asarray(stats.binom.cdf(c, n, p))
    defectives = np.round(p * lot).astype(int)
    return np.array([stats.hypergeom.cdf(c, lot, d, n) for d in defectives])


def _accept_double(
    p: np.ndarray, n1: int, c1: int, r1: int, n2: int, c2: int
) -> tuple[np.ndarray, np.ndarray]:
    """Chance of acceptance and of needing a second sample (binomial)."""
    pa = stats.binom.cdf(c1, n1, p)
    second = np.zeros_like(p)
    for d1 in range(c1 + 1, r1):
        pd1 = stats.binom.pmf(d1, n1, p)
        second += pd1
        pa = pa + pd1 * stats.binom.cdf(c2 - d1, n2, p)
    return np.asarray(pa), np.asarray(second)


def sampling_plan(
    n: int,
    c: int,
    lot_size: int | None = None,
    aql: float | None = None,
    ltpd: float | None = None,
    n2: int | None = None,
    c2: int | None = None,
    r1: int | None = None,
) -> OpsReport:
    """Evaluate an attribute acceptance sampling plan.

    Parameters
    ----------
    n, c : int
        Sample size and acceptance number: accept the lot if at most ``c`` of the
        ``n`` items inspected are defective.
    lot_size : int, optional
        Lot size N. Gives exact (hypergeometric) chances for a single plan and
        the AOQ and ATI with rectifying inspection.
    aql, ltpd : float, optional
        Acceptable quality level and lot tolerance percent defective, as shares
        (0.01 for 1%). Give the producer's risk (rejecting a good lot) and the
        consumer's risk (accepting a bad lot).
    n2, c2, r1 : int, optional
        A double plan: if the first sample has more than ``c`` but fewer than
        ``r1`` defectives, take a second sample of ``n2``; accept if the total is
        at most ``c2``. By default r1 = c2 + 1.

    Notes
    -----
    Single plan: Pa = P(D <= c), D ~ binomial(n, p) (or hypergeometric with the
    lot size). AOQ = Pa p (N - n) / N; ATI = n + (1 - Pa)(N - n) (Montgomery,
    2019, sec. 15.2).
    """
    nn = _whole(n, "n", 1)
    cc = _whole(c, "c", 0)
    if cc >= nn:
        raise ValueError("c must be smaller than n.")
    lot = None if lot_size is None else _whole(lot_size, "lot_size", nn)
    double = n2 is not None
    grid = np.unique(np.concatenate([np.linspace(0, 0.2, 41), [v for v in (aql, ltpd) if v is not None]]))
    if double:
        nn2 = _whole(n2, "n2", 1)
        cc2 = _whole(c2 if c2 is not None else -1, "c2", cc + 1)
        rr1 = cc2 + 1 if r1 is None else _whole(r1, "r1", cc + 2)
        pa, second = _accept_double(grid, nn, cc, rr1, nn2, cc2)
        asn = nn + second * nn2
    else:
        pa = _accept_single(grid, nn, cc, lot)
        asn = np.full(grid.size, float(nn))
    oc = pd.DataFrame({"defective_share": grid, "p_accept": pa, "average_sample_number": asn})
    if lot is not None and not double:
        oc["aoq"] = pa * grid * (lot - nn) / lot
        oc["ati"] = nn + (1 - pa) * (lot - nn)
    values: dict[str, Any] = {"n": nn, "c": cc}
    lines = []
    if aql is not None:
        a = probability(aql, "aql")
        pa_a = float(np.interp(a, grid, pa))
        values.update({"p_accept_aql": pa_a, "producer_risk": 1 - pa_a})
        lines.append(
            M(
                "At the AQL ({q}% defective) the plan accepts {p}% of lots: the producer's risk is {r}%.",
                "Pada AQL ({q}% cacat) rencana menerima {p}% lot: risiko produsen {r}%.",
                q=fmt(100 * a, 2),
                p=fmt(100 * pa_a, 1),
                r=fmt(100 * (1 - pa_a), 1),
            )
        )
    if ltpd is not None:
        lt = probability(ltpd, "ltpd")
        pa_l = float(np.interp(lt, grid, pa))
        values.update({"p_accept_ltpd": pa_l, "consumer_risk": pa_l})
        lines.append(
            M(
                "At the LTPD ({q}% defective) it still accepts {p}% of lots: the consumer's risk is {p}%.",
                "Pada LTPD ({q}% cacat) rencana masih menerima {p}% lot: risiko konsumen {p}%.",
                q=fmt(100 * lt, 2),
                p=fmt(100 * pa_l, 1),
            )
        )
    if "aoq" in oc:
        aoql = float(oc["aoq"].max())
        values["aoql"] = aoql
        lines.append(
            M(
                "With rejected lots fully inspected, outgoing quality is never worse than {a}% defective (AOQL).",
                "Bila lot yang ditolak diperiksa seluruhnya, mutu yang keluar tidak pernah lebih buruk dari {a}% cacat (AOQL).",
                a=fmt(100 * aoql, 3),
            )
        )
    lines.insert(
        0,
        M(
            "Plan: inspect {n} items, accept the lot if {c} or fewer are defective{d}.",
            "Rencana: periksa {n} barang, terima lot bila {c} atau kurang yang cacat{d}.",
            n=nn,
            c=cc,
            d=M(
                "; between {c1} and {r} take {n2} more and accept if the total is {c2} or fewer",
                "; antara {c1} dan {r} ambil {n2} lagi dan terima bila totalnya {c2} atau kurang",
                c1=cc + 1,
                r=(rr1 - 1) if double else 0,
                n2=n2 or 0,
                c2=c2 or 0,
            )
            if double
            else "",
        ),
    )

    def plot(ax: Any, language: str) -> None:
        ax.plot(100 * oc["defective_share"], oc["p_accept"], color="#1f4e79")
        ax.set_xlabel("% cacat dalam lot" if language == "id" else "% defective in the lot")
        ax.set_ylabel("Peluang diterima" if language == "id" else "Chance of acceptance")
        ax.set_title("Kurva OC" if language == "id" else "OC curve")

    return ops_report(
        method=("Acceptance sampling plan", "Rencana sampling penerimaan"),
        about=(
            "Shows how often a sampling plan accepts lots of each quality, so you can judge the risks for buyer and seller.",
            "Menunjukkan seberapa sering rencana sampling menerima lot dengan berbagai mutu, untuk menilai risiko pembeli dan penjual.",
        ),
        sections=[
            Section(
                ("Sampling plan", "Rencana sampling"),
                list(lines),
                table=oc.iloc[::5].reset_index(drop=True),
                table_id_columns={"defective_share": "porsi_cacat", "p_accept": "peluang_diterima"},
                digits=4,
            )
        ],
        values=values,
        tables={"oc": oc},
        plotter=plot,
    )


def find_sampling_plan(
    aql: float, ltpd: float, producer_risk: float = 0.05, consumer_risk: float = 0.10, max_n: int = 5000
) -> OpsReport:
    """The smallest single sampling plan (n, c) with P(accept | AQL) >= 1 - alpha and P(accept | LTPD) <= beta.

    Binomial search over c = 0, 1, 2, ...: for each c, the largest n that still
    protects the producer is compared with the smallest n that protects the
    consumer (Schilling & Neubauer, 2017, ch. 4).
    """
    a = probability(aql, "aql")
    lt = probability(ltpd, "ltpd")
    if not a < lt:
        raise ValueError("aql must be smaller than ltpd.")
    al = probability(producer_risk, "producer_risk")
    be = probability(consumer_risk, "consumer_risk")
    limit = _whole(max_n, "max_n", 2)
    for c in range(0, limit):
        n = c + 1
        while n <= limit and stats.binom.cdf(c, n, lt) > be:
            n += 1
        if n > limit:
            break
        if stats.binom.cdf(c, n, a) >= 1 - al:
            rep = sampling_plan(n, c, aql=a, ltpd=lt)
            rep.method = ("Sampling plan search", "Pencarian rencana sampling")
            rep.sections[0].lines.insert(
                0,
                M(
                    "Smallest plan that keeps the producer's risk at most {a}% and the consumer's risk at most {b}%: n = {n}, c = {c}.",
                    "Rencana terkecil yang menjaga risiko produsen paling banyak {a}% dan risiko konsumen paling banyak {b}%: n = {n}, c = {c}.",
                    a=fmt(100 * al, 0),
                    b=fmt(100 * be, 0),
                    n=n,
                    c=c,
                ),
            )
            return rep
    raise ValueError(
        f"No plan with n up to {limit} meets both risks. Widen the gap between AQL and LTPD or accept higher risks."
    )


def tolerance_interval(
    values: Any,
    coverage: float = 0.95,
    confidence: float = 0.95,
    sides: int = 2,
    method: str = "normal",
) -> OpsReport:
    """Statistical tolerance interval: where a share ``coverage`` of all future values will fall.

    Parameters
    ----------
    coverage : float, default 0.95
        Share of the population the interval should hold.
    confidence : float, default 0.95
    sides : {1, 2}
        Two-sided interval, or one-sided lower and upper bounds.
    method : {"normal", "nonparametric"}
        Normal theory, or distribution-free (from the sample minimum and maximum).

    Notes
    -----
    One-sided normal factor k = t'(confidence; n - 1, z_P sqrt(n)) / sqrt(n)
    (noncentral t, exact). Two-sided: Howe (1969),
    k = sqrt((n - 1)(1 + 1/n) z^2_((1+P)/2) / chi2_(1-confidence; n-1)).
    Distribution-free: the confidence that [min, max] holds a share P is
    1 - n P^(n-1) + (n - 1) P^n (Wilks, 1941).
    """
    x = numbers(values, "values", min_size=3)
    P = probability(coverage, "coverage")
    g = probability(confidence, "confidence")
    if sides not in (1, 2):
        raise ValueError("sides must be 1 or 2.")
    how = check_choice(method, "method", ("normal", "nonparametric"))
    n = x.size
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    if how == "nonparametric":
        lo_v, hi_v = float(x.min()), float(x.max())
        achieved = 1 - n * P ** (n - 1) + (n - 1) * P**n if sides == 2 else 1 - P**n
        k = float("nan")
        lines = [
            M(
                "The range of the data, {l} to {u}, holds {p}% of future values with {c}% confidence.",
                "Rentang data, {l} sampai {u}, memuat {p}% nilai mendatang dengan keyakinan {c}%.",
                l=fmt(lo_v, 4),
                u=fmt(hi_v, 4),
                p=fmt(100 * P, 1),
                c=fmt(100 * achieved, 1),
            )
        ]
        if achieved < g:
            needed = next(m for m in range(n, 100_000) if 1 - m * P ** (m - 1) + (m - 1) * P**m >= g)
            lines.append(
                M(
                    "That is below the {c}% you asked for; about {m} values are needed without a normal assumption.",
                    "Itu di bawah {c}% yang diminta; dibutuhkan sekitar {m} nilai tanpa asumsi normal.",
                    c=fmt(100 * g, 0),
                    m=needed,
                )
            )
        values_out: dict[str, Any] = {"lower": lo_v, "upper": hi_v, "achieved_confidence": achieved}
    else:
        if sides == 1:
            k = float(stats.nct.ppf(g, n - 1, stats.norm.ppf(P) * np.sqrt(n)) / np.sqrt(n))
        else:
            z = float(stats.norm.ppf((1 + P) / 2))
            k = float(np.sqrt((n - 1) * (1 + 1 / n) * z**2 / stats.chi2.ppf(1 - g, n - 1)))
        lo_v, hi_v = mean - k * sd, mean + k * sd
        lines = [
            M(
                "{what}: {l} to {u} (k = {k}). With {c}% confidence, at least {p}% of all values fall {where}.",
                "{what}: {l} sampai {u} (k = {k}). Dengan keyakinan {c}%, sedikitnya {p}% dari semua nilai berada {where}.",
                what=M("Two-sided tolerance interval", "Selang toleransi dua sisi")
                if sides == 2
                else M("One-sided tolerance bounds", "Batas toleransi satu sisi"),
                l=fmt(lo_v, 4),
                u=fmt(hi_v, 4),
                k=fmt(k, 4),
                c=fmt(100 * g, 0),
                p=fmt(100 * P, 1),
                where=M("inside it", "di dalamnya")
                if sides == 2
                else M(
                    "above the lower bound (or below the upper bound)",
                    "di atas batas bawah (atau di bawah batas atas)",
                ),
            ),
            M(
                "This assumes normal data; check with pm.shapiro_wilk(...) or use method='nonparametric'.",
                "Ini mengasumsikan data normal; periksa dengan pm.shapiro_wilk(...) atau pakai method='nonparametric'.",
            ),
        ]
        values_out = {"lower": lo_v, "upper": hi_v, "k": k}
    return ops_report(
        method=("Statistical tolerance interval", "Selang toleransi statistik"),
        about=(
            "An interval that covers a chosen share of all individual values, not just the mean, with a chosen confidence.",
            "Selang yang memuat sebagian tertentu dari semua nilai individu, bukan hanya rata-rata, dengan tingkat keyakinan tertentu.",
        ),
        sections=[Section(("Tolerance interval", "Selang toleransi"), list(lines))],
        values={**values_out, "mean": mean, "sd": sd, "n": n},
    )
