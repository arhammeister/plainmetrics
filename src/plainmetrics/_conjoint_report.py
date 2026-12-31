"""Text, shared checks, market simulation, plots and advice for the conjoint analyses.

Private helpers for :mod:`plainmetrics.conjoint`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._advice_core import CITE, ISSUES, SOURCES, Msg
from ._conjoint_core import Coder
from ._methods_core import BiResult, MethodReport, Section, Text, bi_result
from ._result import format_number, format_p

FAMILY = "conjoint"

ISSUES.setdefault(FAMILY, ("Conjoint analysis", "Analisis konjoin"))

_SOURCES = {
    "green_srinivasan1978": (
        "Green, P. E., & Srinivasan, V. (1978). Conjoint analysis in consumer research: Issues and outlook. "
        "Journal of Consumer Research, 5(2), 103-123."
    ),
    "green_srinivasan1990": (
        "Green, P. E., & Srinivasan, V. (1990). Conjoint analysis in marketing: New developments with "
        "implications for research and practice. Journal of Marketing, 54(4), 3-19."
    ),
    "wittink1990": (
        "Wittink, D. R., Krishnamurthi, L., & Reibstein, D. J. (1990). The effect of differences in the number "
        "of attribute levels on conjoint results. Marketing Letters, 1(2), 113-123."
    ),
    "mcfadden1974": (
        "McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), "
        "Frontiers in Econometrics (pp. 105-142). Academic Press."
    ),
    "mcfadden1979": (
        "McFadden, D. (1979). Quantitative methods for analysing travel behaviour of individuals: Some recent "
        "developments. In D. A. Hensher & P. R. Stopher (Eds.), Behavioural Travel Modelling (pp. 279-318). "
        "Croom Helm."
    ),
    "louviere_woodworth1983": (
        "Louviere, J. J., & Woodworth, G. (1983). Design and analysis of simulated consumer choice or "
        "allocation experiments: An approach based on aggregate data. Journal of Marketing Research, 20(4), "
        "350-367."
    ),
    "orme2010": (
        "Orme, B. K. (2010). Getting Started with Conjoint Analysis: Strategies for Product Design and Pricing "
        "Research (2nd ed.). Research Publishers."
    ),
    "johnson_orme1996": (
        "Johnson, R. M., & Orme, B. K. (1996). How many questions should you ask in choice-based conjoint "
        "studies? Sawtooth Software Research Paper Series."
    ),
    "kuhfeld1994": (
        "Kuhfeld, W. F., Tobias, R. D., & Garratt, M. (1994). Efficient experimental design with marketing "
        "research applications. Journal of Marketing Research, 31(4), 545-557."
    ),
    "train2009": "Train, K. E. (2009). Discrete Choice Methods with Simulation (2nd ed.). Cambridge University Press.",
    "hensher2015": (
        "Hensher, D. A., Rose, J. M., & Greene, W. H. (2015). Applied Choice Analysis (2nd ed.). "
        "Cambridge University Press."
    ),
    "bak2012": (
        "Bak, A., & Bartlomowicz, T. (2012). Conjoint analysis method and its implementation in conjoint R "
        "package. In J. Pociecha & R. Decker (Eds.), Data Analysis Methods and its Applications (pp. 239-248). "
        "C.H. Beck."
    ),
    "chow1960": (
        "Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. "
        "Econometrica, 28(3), 591-605."
    ),
    "rossi2005": (
        "Rossi, P. E., Allenby, G. M., & McCulloch, R. (2005). Bayesian Statistics and Marketing. Wiley."
    ),
    "fedorov1972": "Fedorov, V. V. (1972). Theory of Optimal Experiments. Academic Press.",
}
_CITE = {
    "green_srinivasan1978": "Green & Srinivasan, 1978",
    "green_srinivasan1990": "Green & Srinivasan, 1990",
    "wittink1990": "Wittink et al., 1990",
    "mcfadden1974": "McFadden, 1974",
    "mcfadden1979": "McFadden, 1979",
    "louviere_woodworth1983": "Louviere & Woodworth, 1983",
    "orme2010": "Orme, 2010",
    "johnson_orme1996": "Johnson & Orme, 1996",
    "kuhfeld1994": "Kuhfeld et al., 1994",
    "train2009": "Train, 2009",
    "hensher2015": "Hensher et al., 2015",
    "bak2012": "Bak & Bartlomowicz, 2012",
    "chow1960": "Chow, 1960",
    "rossi2005": "Rossi et al., 2005",
    "fedorov1972": "Fedorov, 1972",
}
for _k, _v in _SOURCES.items():
    SOURCES.setdefault(_k, _v)
    CITE.setdefault(_k, _CITE[_k])


def fmt(x: Any, digits: int = 2) -> str:
    return format_number(x, digits)


def pct(x: Any) -> str:
    return f"{format_number(x, 1)}%"


def level_label(attr: str, level: Any) -> str:
    return f"{attr} = {level}"


# ---------------------------------------------------------------------------------------------------
# Report mixin
# ---------------------------------------------------------------------------------------------------


class ReportMixin:
    """``explain()``, ``summary()``, ``print()`` and friends from ``_pm_report``."""

    alpha: float

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:  # pragma: no cover
        raise NotImplementedError

    def report(self, alpha: float | None = None, checks: bool = True) -> MethodReport:
        """The full reading as a :class:`~plainmetrics.MethodReport` (sections, tables and checks)."""
        return self._pm_report(alpha=self.alpha if alpha is None else alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """Plain-language explanation: what was done, what it found, and every check in full."""
        return self.report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading and one line per check."""
        return self.report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown, for a notebook or a report."""
        return self.report().to_markdown(level, language)

    @property
    def checks(self) -> list[BiResult]:
        """The checks of this analysis (each a :class:`~plainmetrics.Result`)."""
        return [r for r in self.report().results if isinstance(r, BiResult)]

    def _repr_html_(self) -> str:
        return self.report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------


def partworth_table(
    coder: Coder, params: np.ndarray, cov: np.ndarray | None, z: float, ref_dummy: bool
) -> pd.DataFrame:
    """Part-worth of every level with standard error and confidence interval."""
    pw = coder.partworths(params)
    rows = []
    se = np.full(len(pw), np.nan)
    if cov is not None and np.all(np.isfinite(cov)):
        V = coder.L @ cov @ coder.L.T
        se = np.sqrt(np.clip(np.diag(V), 0, None))
    for i, (a, lv) in enumerate(coder.level_index):
        s = se[i]
        if a not in coder.linear and ref_dummy and s < 1e-12:
            s = np.nan  # the baseline level of dummy coding is fixed at 0
        if a in coder.linear:
            s = np.nan  # the utility of a value of a linear attribute is beta * value; see the coefficients
        rows.append(
            {
                "attribute": a,
                "level": lv,
                "part_worth": pw[i],
                "se": s,
                "ci_low": pw[i] - z * s,
                "ci_high": pw[i] + z * s,
            }
        )
    return pd.DataFrame(rows)


PW_ID = {
    "attribute": "atribut",
    "level": "level",
    "part_worth": "part-worth",
    "se": "SE",
    "ci_low": "CI bawah",
    "ci_high": "CI atas",
}


def partworth_lines(
    pw: pd.DataFrame, attributes: list[str], unit: Text = ("rating points", "poin rating")
) -> list[Text | Any]:
    """One sentence per attribute: its best and worst level and the gap between them."""
    lines: list[Text | Any] = []
    for a in attributes:
        sub = pw[pw.attribute == a]
        best = sub.loc[sub.part_worth.idxmax()]
        worst = sub.loc[sub.part_worth.idxmin()]
        lines.append(
            (
                f"{a}: {best.level} is liked most ({fmt(best.part_worth)}) and {worst.level} least "
                f"({fmt(worst.part_worth)}); moving from {worst.level} to {best.level} adds "
                f"{fmt(best.part_worth - worst.part_worth)} {unit[0]}.",
                f"{a}: {best.level} paling disukai ({fmt(best.part_worth)}) dan {worst.level} paling tidak disukai "
                f"({fmt(worst.part_worth)}); berpindah dari {worst.level} ke {best.level} menambah "
                f"{fmt(best.part_worth - worst.part_worth)} {unit[1]}.",
            )
        )
    return lines


# ---------------------------------------------------------------------------------------------------
# Shared checks
# ---------------------------------------------------------------------------------------------------


def check_levels_effect(coder: Coder, imp: pd.Series, prefix: str) -> BiResult | None:
    """Number-of-levels effect: attributes with more levels tend to look more important.

    Only attributes with levels count (not those entered as numbers); ``None`` with fewer than two of them.
    """
    cat = [a for a in coder.attributes if a not in coder.linear]
    if len(cat) < 2:
        return None
    counts = {a: len(coder.levels[a]) for a in cat}
    test = ("Number-of-levels effect", "Efek jumlah level")
    checks = (
        "Whether the attributes have different numbers of levels, which can make some look more important.",
        "Apakah jumlah level tiap atribut berbeda, yang bisa membuat sebagian atribut tampak lebih penting.",
    )
    if len(set(counts.values())) <= 1:
        k = next(iter(counts.values())) if counts else 0
        return bi_result(
            key=f"{prefix}_levels",
            outcome="equal",
            test=test,
            checks=checks,
            verdict=(
                f"Every attribute has the same number of levels ({k}), so the importance scores can be compared fairly.",
                f"Semua atribut punya jumlah level yang sama ({k}), jadi skor kepentingannya bisa dibandingkan dengan adil.",
            ),
            meaning=(
                "Importance is not pushed up for any attribute just because it was split into more levels.",
                "Tidak ada atribut yang kepentingannya naik hanya karena dipecah menjadi lebih banyak level.",
            ),
            next_step=(
                "No action needed.",
                "Tidak perlu tindakan.",
            ),
            problem=False,
            details={"levels": counts},
        )
    most = max(counts, key=lambda a: counts[a])
    fewest = min(counts, key=lambda a: counts[a])
    listing = ", ".join(f"{a} {n}" for a, n in counts.items())
    return bi_result(
        key=f"{prefix}_levels",
        outcome="unequal",
        test=test,
        checks=checks,
        verdict=(
            f"The attributes have different numbers of levels ({listing}).",
            f"Jumlah level tiap atribut berbeda ({listing}).",
        ),
        meaning=(
            f"Wittink, Krishnamurthi and Reibstein (1990) found that an attribute split into more levels tends to "
            f"get a higher importance score, even when people care about it just as much. So part of the gap "
            f"between {most} ({counts[most]} levels, {fmt(imp.get(most), 1)}%) and {fewest} ({counts[fewest]} levels, "
            f"{fmt(imp.get(fewest), 1)}%) may come from the design, not from people's minds.",
            f"Wittink, Krishnamurthi, dan Reibstein (1990) menemukan bahwa atribut yang dipecah menjadi lebih banyak "
            f"level cenderung mendapat skor kepentingan lebih tinggi, meskipun orang sama pedulinya. Jadi sebagian "
            f"selisih antara {most} ({counts[most]} level, {fmt(imp.get(most), 1)}%) dan {fewest} ({counts[fewest]} "
            f"level, {fmt(imp.get(fewest), 1)}%) mungkin berasal dari desain, bukan dari pikiran responden.",
        ),
        next_step=(
            "Compare importance between attributes with care, and say so in your write-up. In a new study, give "
            "the attributes the same number of levels where you can.",
            "Bandingkan kepentingan antaratribut dengan hati-hati, dan sebutkan hal ini dalam laporan Anda. Pada "
            "penelitian berikutnya, usahakan jumlah level tiap atribut sama.",
        ),
        problem=None,
        details={"levels": counts},
    )


def check_dominance(
    imp: pd.Series, prefix: str, threshold: float = 50.0, who: Text | None = None
) -> BiResult:
    """One attribute carries half or more of the importance."""
    top = str(imp.idxmax())
    val = float(imp.max())
    who = who or ("on average", "rata-rata")
    test = ("Dominant attribute", "Atribut yang mendominasi")
    checks = (
        "Whether one attribute alone drives most of the preferences.",
        "Apakah satu atribut saja yang paling menentukan preferensi.",
    )
    if val >= threshold:
        return bi_result(
            key=f"{prefix}_dominance",
            outcome="dominant",
            test=test,
            checks=checks,
            verdict=(
                f"{top} carries {pct(val)} of the importance ({who[0]}), which is {threshold:g}% or more.",
                f"{top} memegang {pct(val)} dari kepentingan ({who[1]}), yaitu {threshold:g}% atau lebih.",
            ),
            meaning=(
                f"People may be choosing mainly by {top} and paying little attention to the rest. Conjoint "
                "assumes people trade attributes off against each other (a good level of one can make up for a "
                "poor level of another; Hair et al., 2019). When one attribute dominates, the small part-worths "
                "of the others are measured less well.",
                f"Responden mungkin memilih terutama berdasarkan {top} dan kurang memperhatikan atribut lain. "
                "Konjoin mengasumsikan orang menimbang atribut satu sama lain (level yang baik pada satu atribut "
                "bisa menutupi level yang buruk pada atribut lain; Hair dkk., 2019). Bila satu atribut mendominasi, "
                "part-worth atribut lain yang kecil terukur kurang baik.",
            ),
            next_step=(
                f"Check whether the levels of {top} are too far apart (for example, a very wide price range). "
                "Report it as a finding; in a new study, narrow its range.",
                f"Periksa apakah level {top} terlalu berjauhan (misalnya rentang harga yang sangat lebar). "
                "Laporkan sebagai temuan; pada penelitian berikutnya, persempit rentangnya.",
            ),
            problem=True,
            details={"attribute": top, "importance": val, "threshold": threshold},
        )
    return bi_result(
        key=f"{prefix}_dominance",
        outcome="balanced",
        test=test,
        checks=checks,
        verdict=(
            f"No one attribute rules. The top one, {top}, has {pct(val)} ({who[0]}), below {threshold:g}%.",
            f"Tidak ada atribut yang mendominasi. Yang terbesar, {top}, memegang {pct(val)} ({who[1]}), di bawah "
            f"{threshold:g}%.",
        ),
        meaning=(
            "People seem to look at several attributes at once, as conjoint expects.",
            "Responden tampaknya menimbang beberapa atribut sekaligus, sesuai asumsi konjoin.",
        ),
        next_step=("No action needed.", "Tidak perlu tindakan."),
        problem=False,
        details={"attribute": top, "importance": val, "threshold": threshold},
    )


ORDER_WORDS = ("increasing", "decreasing")


def check_ordered(ordered: dict[str, str] | None, coder: Coder) -> dict[str, str]:
    out: dict[str, str] = {}
    for a, d in (ordered or {}).items():
        if a not in coder.attributes:
            raise KeyError(
                f"ordered= names {a!r}, which is not one of the attributes ({', '.join(coder.attributes)})."
            )
        if d not in ORDER_WORDS:
            raise ValueError(
                f"ordered[{a!r}] must be 'increasing' (utility should rise along the levels, e.g. quality) or "
                f"'decreasing' (utility should fall, e.g. price); got {d!r}."
            )
        out[a] = d
    return out


def reversed_attrs(coder: Coder, pw: np.ndarray, ordered: dict[str, str], tol: float = 1e-9) -> list[str]:
    """Ordered attributes whose part-worths go the wrong way somewhere along the levels."""
    bad = []
    for a, d in ordered.items():
        vals = pw[coder.attribute_rows(a)]
        steps = np.diff(vals)
        if (d == "increasing" and np.any(steps < -tol)) or (d == "decreasing" and np.any(steps > tol)):
            bad.append(a)
    return bad


def check_reversals(
    coder: Coder,
    ordered: dict[str, str],
    pw: np.ndarray,
    prefix: str,
    individual: np.ndarray | None = None,
    respondents: list[Any] | None = None,
    share_limit: float = 25.0,
) -> BiResult:
    """Reversed (illogical) part-worths for attributes the user marked as ordered."""
    test = ("Reversed part-worths for ordered attributes", "Part-worth terbalik pada atribut berurutan")
    order_text = ", ".join(f"{a} ({d})" for a, d in ordered.items())
    order_text_id = ", ".join(f"{a} ({'naik' if d == 'increasing' else 'turun'})" for a, d in ordered.items())
    checks = (
        f"Whether the utilities follow the order you expect: {order_text}.",
        f"Apakah utilitas mengikuti urutan yang Anda harapkan: {order_text_id}.",
    )
    agg_bad = reversed_attrs(coder, pw, ordered)
    share = None
    n_bad = 0
    per_attr: dict[str, int] = {}
    who: list[Any] = []
    if individual is not None and respondents is not None:
        for a in ordered:
            per_attr[a] = 0
        for r, row in zip(respondents, individual, strict=True):
            bad = reversed_attrs(coder, row, ordered)
            for a in bad:
                per_attr[a] += 1
            if bad:
                n_bad += 1
                who.append(r)
        share = 100.0 * n_bad / max(1, len(respondents))
    details: dict[str, Any] = {
        "ordered": ordered,
        "aggregate_reversed": agg_bad,
        "n_respondents_reversed": n_bad,
        "share_respondents_reversed": share,
        "per_attribute": per_attr,
        "respondents": who,
    }
    if agg_bad:
        names = ", ".join(agg_bad)
        return bi_result(
            key=f"{prefix}_reversals",
            outcome="aggregate",
            test=test,
            checks=checks,
            verdict=(
                f"For the whole sample, the part-worths of {names} go against the order you expect.",
                f"Untuk seluruh sampel, part-worth {names} berlawanan dengan urutan yang Anda harapkan.",
            ),
            meaning=(
                "A reversal like a higher price being liked more is illogical for most products. It often means "
                "people used price as a sign of quality, misread the task, or the levels are too close to tell apart.",
                "Pembalikan seperti harga lebih mahal yang justru lebih disukai tidak logis untuk kebanyakan produk. "
                "Biasanya responden memakai harga sebagai tanda kualitas, salah memahami tugas, atau levelnya terlalu "
                "mirip untuk dibedakan.",
            ),
            next_step=(
                "Look at the part-worth table and the confidence intervals: if they overlap, the reversal may be "
                "noise. Explain it in your write-up; do not hide it.",
                "Lihat tabel part-worth dan selang kepercayaannya: bila saling tumpang tindih, pembalikan itu mungkin "
                "hanya gangguan acak. Jelaskan di laporan Anda; jangan disembunyikan.",
            ),
            problem=True,
            statistic=share,
            statistic_name="% (reversed)",
            details=details,
        )
    if share is not None and share >= share_limit:
        return bi_result(
            key=f"{prefix}_reversals",
            outcome="individual",
            test=test,
            checks=checks,
            verdict=(
                f"The whole-sample part-worths follow the expected order, but {n_bad} of {len(respondents or [])} "
                f"respondents ({pct(share)}) have at least one reversal.",
                f"Part-worth seluruh sampel mengikuti urutan yang diharapkan, tetapi {n_bad} dari "
                f"{len(respondents or [])} responden ({pct(share)}) punya setidaknya satu pembalikan.",
            ),
            meaning=(
                f"plainmetrics flags this when {share_limit:g}% or more of the respondents have reversals. Many "
                "reversals often mean careless answers or levels that are too close together.",
                f"plainmetrics menandai hal ini bila {share_limit:g}% responden atau lebih mengalami pembalikan. "
                "Banyak pembalikan sering berarti jawaban asal-asalan atau level yang terlalu berdekatan.",
            ),
            next_step=(
                "See details['respondents'] for who they are, and check whether the results change without them "
                "(a sensitivity check).",
                "Lihat details['respondents'] untuk daftar responden tersebut, lalu periksa apakah hasilnya berubah "
                "tanpa mereka (uji sensitivitas).",
            ),
            problem=True,
            statistic=share,
            statistic_name="% (reversed)",
            details=details,
        )
    extra_en = extra_id = ""
    if share is not None:
        extra_en = f" {n_bad} of {len(respondents or [])} respondents ({pct(share)}) have a reversal, below the {share_limit:g}% flag."
        extra_id = f" {n_bad} dari {len(respondents or [])} responden ({pct(share)}) mengalami pembalikan, di bawah batas {share_limit:g}%."
    return bi_result(
        key=f"{prefix}_reversals",
        outcome="fine",
        test=test,
        checks=checks,
        verdict=(
            "For the whole sample, the part-worths follow the order you expect." + extra_en,
            "Untuk seluruh sampel, part-worth mengikuti urutan yang Anda harapkan." + extra_id,
        ),
        meaning=(
            "The results make sense: better levels are liked more.",
            "Hasilnya masuk akal: level yang lebih baik lebih disukai.",
        ),
        next_step=("No action needed.", "Tidak perlu tindakan."),
        problem=False,
        statistic=share,
        statistic_name="% (reversed)",
        details=details,
    )


def balance_table(coder: Coder, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in coder.attributes:
        if a in coder.linear:
            counts = frame[a].value_counts()
            for lv in coder.levels[a]:
                rows.append({"attribute": a, "level": lv, "count": int(counts.get(lv, 0))})
            continue
        counts = frame[a].value_counts()
        for lv in coder.levels[a]:
            rows.append({"attribute": a, "level": lv, "count": int(counts.get(lv, 0))})
    tab = pd.DataFrame(rows)
    tab["share"] = tab["count"] / tab.groupby("attribute")["count"].transform("sum") * 100
    return tab


def max_abs_corr(coder: Coder, X: np.ndarray) -> tuple[float, tuple[str, str] | None]:
    """Largest absolute correlation between model columns of different attributes."""
    best = 0.0
    pair: tuple[str, str] | None = None
    owner: list[str] = []
    for a in coder.attributes:
        owner += [a] * len(coder.attribute_cols(a))
    sd = X.std(axis=0)
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            if owner[i] == owner[j] or sd[i] == 0 or sd[j] == 0:
                continue
            r = abs(float(np.corrcoef(X[:, i], X[:, j])[0, 1]))
            if r > best + 1e-12:
                best, pair = r, (owner[i], owner[j])
    return best, pair


def design_d_efficiency(coder: Coder, frame: pd.DataFrame) -> float | None:
    """D-efficiency (%) of the distinct profiles in ``frame``; None when an attribute is entered as a number."""
    if coder.linear:
        return None
    from ._conjoint_core import d_efficiency

    prof = frame.drop_duplicates(subset=coder.attributes)
    codes = np.column_stack([[coder.levels[a].index(v) for v in prof[a]] for a in coder.attributes])
    return d_efficiency(codes, [len(coder.levels[a]) for a in coder.attributes])


def check_balance(coder: Coder, frame: pd.DataFrame, X: np.ndarray, prefix: str, what: Text) -> BiResult:
    """Level balance (each level shown equally often) and how independent the attributes are."""
    tab = balance_table(coder, frame)
    worst_ratio = 1.0
    worst_attr = ""
    for a in [x for x in coder.attributes if x not in coder.linear]:
        c = tab.loc[tab.attribute == a, "count"].to_numpy(dtype=float)
        ratio = float(c.max() / c.min()) if c.min() > 0 else float("inf")
        if ratio > worst_ratio:
            worst_ratio, worst_attr = ratio, a
    r, pair = max_abs_corr(coder, X)
    deff = design_d_efficiency(coder, frame)
    test = ("Level balance and independence of attributes", "Keseimbangan level dan independensi atribut")
    checks = (
        f"Whether levels show up about equally often in the {what[0]}, and whether attributes vary on their own.",
        f"Apakah setiap level muncul kira-kira sama seringnya dalam {what[1]}, dan apakah atribut berubah "
        "secara independen satu sama lain.",
    )
    details = {
        "counts": tab,
        "max_count_ratio": worst_ratio,
        "max_abs_correlation": r,
        "pair": pair,
        "d_efficiency": deff,
    }
    pair_en = f" (between {pair[0]} and {pair[1]})" if pair else ""
    pair_id = f" (antara {pair[0]} dan {pair[1]})" if pair else ""
    if worst_ratio > 2 or r >= 0.5:
        return bi_result(
            key=f"{prefix}_balance",
            outcome="unbalanced",
            test=test,
            checks=checks,
            verdict=(
                f"The design is uneven. In {worst_attr or 'one attribute'}, the most used level is shown "
                f"{fmt(worst_ratio, 1)} times as often as the least used one. The largest correlation between "
                f"attributes is {fmt(r)}{pair_en}.",
                f"Desainnya tidak seimbang. Pada {worst_attr or 'satu atribut'}, level yang paling sering dipakai "
                f"tampil {fmt(worst_ratio, 1)} kali lebih sering daripada yang paling jarang. Korelasi terbesar "
                f"antaratribut adalah {fmt(r)}{pair_id}.",
            ),
            meaning=(
                "plainmetrics flags a level shown more than twice as often as another, or a correlation of 0.5 or "
                "more. Rare levels get wide confidence intervals, and correlated attributes are hard to tell apart "
                "(Kuhfeld et al., 1994).",
                "plainmetrics menandai level yang tampil lebih dari dua kali lebih sering daripada level lain, atau "
                "korelasi 0,5 atau lebih. Level yang jarang muncul mendapat selang kepercayaan lebar, dan atribut yang "
                "berkorelasi sulit dipisahkan efeknya (Kuhfeld dkk., 1994).",
            ),
            next_step=(
                "Read the part-worths of rare levels with care. For a new study, build the profiles with "
                "pm.conjoint_design(), which reports balance and D-efficiency.",
                "Baca part-worth level yang jarang muncul dengan hati-hati. Untuk penelitian baru, susun profil dengan "
                "pm.conjoint_design(), yang melaporkan keseimbangan dan D-efficiency.",
            ),
            problem=True,
            statistic=r,
            statistic_name="max |r|",
            details=details,
        )
    perfect = worst_ratio == 1.0 and r < 1e-9
    if perfect:
        verdict = (
            "Every level appears equally often and the attributes are uncorrelated (an orthogonal, balanced design).",
            "Setiap level muncul sama seringnya dan atribut tidak saling berkorelasi (desain ortogonal dan seimbang).",
        )
    else:
        verdict = (
            f"The design is close to balanced. No level is shown more than {fmt(worst_ratio, 1)} times as often as "
            f"another of its attribute. The largest correlation between attributes is {fmt(r)}{pair_en}.",
            f"Desainnya hampir seimbang. Tidak ada level yang tampil lebih dari {fmt(worst_ratio, 1)} kali lebih "
            f"sering daripada level lain pada atributnya. Korelasi terbesar antaratribut adalah {fmt(r)}{pair_id}.",
        )
    if deff is not None:
        verdict = (
            verdict[0]
            + f" The distinct profiles are {fmt(deff, 1)}% D-efficient (100% = orthogonal and balanced).",
            verdict[1]
            + f" Profil yang berbeda memiliki D-efficiency {fmt(deff, 1)}% (100% = ortogonal dan seimbang).",
        )
    return bi_result(
        key=f"{prefix}_balance",
        outcome="balanced" if perfect else "near",
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=(
            "Each part-worth is estimated from enough cases, and the effects of the attributes can be told apart.",
            "Setiap part-worth diperkirakan dari cukup banyak kasus, dan efek tiap atribut dapat dipisahkan.",
        ),
        next_step=("No action needed.", "Tidak perlu tindakan."),
        problem=False,
        statistic=r,
        statistic_name="max |r|",
        details=details,
    )


# ---------------------------------------------------------------------------------------------------
# Market simulation
# ---------------------------------------------------------------------------------------------------

RULES = ("first_choice", "btl", "logit")
RULE_NAMES: dict[str, Text] = {
    "first_choice": ("first choice (maximum utility)", "pilihan pertama (utilitas maksimum)"),
    "btl": ("share of preference (BTL)", "pangsa preferensi (BTL)"),
    "logit": ("logit", "logit"),
}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def first_choice_shares(U: np.ndarray) -> np.ndarray:
    """Percent of rows whose best product is each column; ties are shared equally."""
    best = U.max(axis=1, keepdims=True)
    top = np.isclose(U, best, rtol=0, atol=1e-12)
    w = top / top.sum(axis=1, keepdims=True)
    return 100.0 * w.mean(axis=0)


def btl_shares(U: np.ndarray) -> tuple[np.ndarray, int]:
    """Bradley-Terry-Luce share of preference: utility / sum of utilities, rows with a negative utility left out."""
    keep = np.all(U >= 0, axis=1) & (U.sum(axis=1) > 0)
    if not keep.any():
        return np.full(U.shape[1], np.nan), 0
    Uk = U[keep]
    return 100.0 * (Uk / Uk.sum(axis=1, keepdims=True)).mean(axis=0), int(keep.sum())


def logit_shares(U: np.ndarray, scale: float = 1.0, exclude_negative: bool = False) -> tuple[np.ndarray, int]:
    keep = np.all(U >= 0, axis=1) if exclude_negative else np.ones(U.shape[0], dtype=bool)
    if not keep.any():
        return np.full(U.shape[1], np.nan), 0
    V = scale * U[keep]
    V = V - V.max(axis=1, keepdims=True)
    e = np.exp(V)
    return 100.0 * (e / e.sum(axis=1, keepdims=True)).mean(axis=0), int(keep.sum())


@dataclass(repr=False)
class SimulationResult(ReportMixin):
    """Predicted shares of a set of products from a fitted conjoint analysis.

    Attributes
    ----------
    products : DataFrame
        The products, one row each, with a level for every attribute.
    shares : DataFrame
        One row per product: ``utility`` (mean total utility) and the share in percent under each rule
        (``first_choice``, ``btl``, ``logit``), plus ``logit_ci_low``/``logit_ci_high`` for choice-based
        conjoint.
    rules : list of str
        The rules used.
    n_respondents : int
        Number of respondents whose utilities were used (1 for a whole-sample model).
    n_used : dict
        Respondents used by each rule (BTL leaves out people with a negative utility).
    scale : float
        Multiplier applied to utilities before the logit rule.
    individual : bool
        True when shares average each respondent's own prediction.
    kind : str
        ``"rating"`` or ``"choice"``.
    """

    products: pd.DataFrame
    shares: pd.DataFrame
    rules: list[str]
    n_respondents: int
    n_used: dict[str, int]
    scale: float
    individual: bool
    kind: str
    alpha: float = 0.05
    notes: list[Text] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"<SimulationResult: {len(self.products)} products, rules {', '.join(self.rules)}>"

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        lines: list[Text | Msg] = []
        names = list(self.shares.index)
        for rule in self.rules:
            col = self.shares[rule]
            if col.isna().all():
                lines.append(
                    (
                        f"{_cap(RULE_NAMES[rule][0])}: no shares, because every respondent has a negative "
                        "utility for some product (BTL needs utilities of 0 or more).",
                        f"{_cap(RULE_NAMES[rule][1])}: tidak ada pangsa, karena setiap responden punya utilitas "
                        "negatif untuk suatu produk (BTL memerlukan utilitas 0 atau lebih).",
                    )
                )
                continue
            best = str(col.idxmax())
            lines.append(
                (
                    f"{_cap(RULE_NAMES[rule][0])}: {best} wins with {pct(col.max())} "
                    + (
                        f"(based on {self.n_used.get(rule, self.n_respondents)} respondent(s))."
                        if self.individual
                        else "(from the whole-sample utilities)."
                    ),
                    f"{_cap(RULE_NAMES[rule][1])}: {best} unggul dengan {pct(col.max())} "
                    + (
                        f"(berdasarkan {self.n_used.get(rule, self.n_respondents)} responden)."
                        if self.individual
                        else "(dari utilitas seluruh sampel)."
                    ),
                )
            )
        lines += self.notes
        rule_lines: dict[str, Text] = {
            "first_choice": (
                "First choice: each person 'buys' the product with the highest total utility; ties are shared."
                if self.individual
                else "First choice: the product with the highest whole-sample utility gets 100% (ties are shared).",
                "Pilihan pertama: setiap orang 'membeli' produk dengan utilitas total tertinggi; bila seri, dibagi rata."
                if self.individual
                else "Pilihan pertama: produk dengan utilitas seluruh sampel tertinggi mendapat 100% (bila seri, "
                "dibagi rata).",
            ),
            "btl": (
                "Share of preference (BTL, Bradley-Terry-Luce): each product gets its utility divided by the sum "
                "of the utilities; people with a negative utility are left out, as in R's conjoint package.",
                "Pangsa preferensi (BTL, Bradley-Terry-Luce): setiap produk mendapat utilitasnya dibagi jumlah "
                "seluruh utilitas; responden dengan utilitas negatif dikeluarkan, seperti pada paket R conjoint.",
            ),
            "logit": (
                f"Logit: each product gets exp(utility x {fmt(self.scale)}) divided by the sum over products. It "
                "assumes that a new product takes share from all others in proportion, even from very "
                "different ones, instead of mostly from its near copies (the IIA assumption; Train, 2009). So two "
                "near-identical products together look stronger than they are.",
                f"Logit: setiap produk mendapat exp(utilitas x {fmt(self.scale)}) dibagi jumlahnya atas semua produk. "
                "Aturan ini mengasumsikan bahwa produk baru mengambil pangsa dari semua produk lain secara proporsional, "
                "bahkan dari produk yang sangat berbeda, bukan terutama dari produk yang mirip (asumsi IIA; Train, "
                "2009). Jadi dua produk yang hampir kembar bersama-sama tampak lebih kuat dari kenyataannya.",
            ),
        }
        how = Section(
            title=("How the shares are worked out", "Cara pangsa dihitung"),
            lines=[rule_lines[r] for r in self.rules],
        )
        tab = self.shares.copy()
        sec = Section(
            title=("Predicted shares (%)", "Perkiraan pangsa (%)"),
            lines=lines,
            table=tab,
            table_id_columns={
                "utility": "utilitas",
                "first_choice": "pilihan pertama",
                "btl": "BTL",
                "logit": "logit",
                "logit_se": "logit SE",
                "logit_ci_low": "logit CI bawah",
                "logit_ci_high": "logit CI atas",
            },
            digits=2,
        )
        prod = Section(title=("Products", "Produk"), lines=[], table=self.products, digits=3)
        return MethodReport(
            title="Notes on the market simulation",
            title_id="Catatan simulasi pasar",
            results=[],
            notes=[],
            method=("Market simulation", "Simulasi pasar"),
            about=(
                f"What share of people would pick each of {len(names)} products, predicted from the conjoint "
                "utilities. Shares are a guide to relative appeal, not a sales forecast: real markets also depend on "
                "awareness, availability and competitors not in the list (Orme, 2010).",
                f"Berapa persen orang akan memilih tiap produk dari {len(names)} produk, diperkirakan dari utilitas "
                "konjoin. Pangsa ini menunjukkan daya tarik relatif, bukan ramalan penjualan: pasar nyata juga "
                "bergantung pada kesadaran merek, ketersediaan, dan pesaing yang tidak ada di daftar (Orme, 2010).",
            ),
            sections=[prod, sec, how],
            tables={"shares": self.shares, "products": self.products},
            fitted=self,
        )

    def plot(self, rule: str | None = None, ax: Any = None) -> Any:
        """Bar chart of the predicted shares (one group of bars per rule, or one rule)."""
        from ._conjoint_plots import plot_shares

        return plot_shares(self, rule=rule, ax=ax)


def product_frame(products: Any, attributes: list[str]) -> pd.DataFrame:
    """Products as a DataFrame (accepts a DataFrame, a list of dicts or a dict of name -> dict)."""
    if isinstance(products, dict):
        frame = pd.DataFrame.from_dict(products, orient="index")
    elif isinstance(products, list):
        frame = pd.DataFrame(products)
        frame.index = [f"product {i + 1}" for i in range(len(frame))]
    elif isinstance(products, pd.DataFrame):
        frame = products.copy()
    else:
        raise TypeError(
            "products must be a DataFrame (one row per product), a list of dicts, or a dict of "
            "name -> {attribute: level}."
        )
    if len(frame) < 1:
        raise ValueError("products is empty; give at least one product (two or more to compare shares).")
    missing = [a for a in attributes if a not in frame.columns]
    if missing:
        raise KeyError(
            f"products is missing attribute(s) {', '.join(missing)}. Each product needs a level for: "
            f"{', '.join(attributes)}."
        )
    frame.index = [str(i) for i in frame.index]
    return frame[attributes]


def check_rules(rules: Any, allowed: tuple[str, ...]) -> list[str]:
    if isinstance(rules, str):
        rules = [rules]
    out = list(rules)
    bad = [r for r in out if r not in allowed]
    if bad or not out:
        raise ValueError(f"rules must be one or more of {', '.join(allowed)}; got {rules!r}.")
    return out


def pvalue_text(p: float | None) -> str:
    return format_p(p)
