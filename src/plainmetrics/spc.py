"""Statistical process control: control charts, run rules, ARL and Pareto (added in 0.5.0).

A control chart shows whether a process is *stable*: whether its ups and downs
are only the usual small noise ("common causes") or whether something unusual
happened ("special causes") that is worth finding and fixing.

- :func:`control_chart` - one call; picks the right chart for your data.
- Variables (measurements): :func:`xbar_r_chart`, :func:`xbar_s_chart`, :func:`imr_chart`.
- Attributes (counts): :func:`p_chart`, :func:`np_chart`, :func:`c_chart`, :func:`u_chart`.
- Small shifts: :func:`cusum_chart`, :func:`ewma_chart`.
- :func:`run_rules` (Western Electric and Nelson), :func:`chart_arl` (OC curve and
  average run length), :func:`control_constants` (A2, D3, D4, d2, d3, c4, ...),
  :func:`pareto`.

Limits and constants follow Montgomery, *Introduction to Statistical Quality
Control* (8th ed., 2019), and match R's ``qcc`` package (Scrucca, 2004): the
constants d2 and d3 are computed exactly by numerical integration, as ``qcc``
does, rather than read from a rounded table.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

from ._advice_core import Msg
from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, labels, numbers, ops_check, ops_report, positive
from ._result import Result

__all__ = [
    "control_chart",
    "xbar_r_chart",
    "xbar_s_chart",
    "imr_chart",
    "p_chart",
    "np_chart",
    "c_chart",
    "u_chart",
    "cusum_chart",
    "ewma_chart",
    "run_rules",
    "chart_arl",
    "control_constants",
    "pareto",
]

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------


@cache
def _d2(n: int) -> float:
    """Mean of the range of n standard normal values."""
    f = lambda x: 1 - (1 - special.ndtr(x)) ** n - special.ndtr(x) ** n  # noqa: E731
    return float(integrate.quad(f, -np.inf, np.inf)[0])


@cache
def _d3(n: int) -> float:
    """Standard deviation of the range of n standard normal values (Tippett, 1925)."""
    F = special.ndtr

    def g(x: float, y: float) -> float:
        return float(1 - F(y) ** n - (1 - F(x)) ** n + (F(y) - F(x)) ** n)

    ew2 = 2 * integrate.dblquad(g, -np.inf, np.inf, lambda y: -np.inf, lambda y: y)[0]
    return float(np.sqrt(ew2 - _d2(n) ** 2))


def _c4(n: int) -> float:
    return float(np.sqrt(2 / (n - 1)) * np.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2)))


def _check_n(n: Any, low: int = 2, high: int = 100) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not low <= int(n) <= high:
        raise ValueError(f"Subgroup size must be a whole number from {low} to {high}; got {n!r}.")
    return int(n)


def control_constants(n: int | Sequence[int] | None = None) -> pd.DataFrame:
    """The control chart constants for subgroup size ``n``.

    Parameters
    ----------
    n : int or list of int, optional
        Subgroup size(s), 2 to 100. By default the usual table for n = 2 to 25.

    Returns
    -------
    pandas.DataFrame
        One row per n with d2, d3, c4, A2, A3, D3, D4, B3 and B4 (Montgomery,
        Appendix VI). For example n = 5 gives A2 = 0.577, D4 = 2.114.
    """
    sizes = list(range(2, 26)) if n is None else ([n] if isinstance(n, (int, np.integer)) else list(n))
    rows = []
    for k in (_check_n(s) for s in sizes):
        d2, d3, c4 = _d2(k), _d3(k), _c4(k)
        rows.append(
            {
                "n": k,
                "d2": d2,
                "d3": d3,
                "c4": c4,
                "A2": 3 / (d2 * np.sqrt(k)),
                "A3": 3 / (c4 * np.sqrt(k)),
                "D3": max(0.0, 1 - 3 * d3 / d2),
                "D4": 1 + 3 * d3 / d2,
                "B3": max(0.0, 1 - 3 * np.sqrt(1 - c4**2) / c4),
                "B4": 1 + 3 * np.sqrt(1 - c4**2) / c4,
            }
        )
    return pd.DataFrame(rows).set_index("n")


# ---------------------------------------------------------------------------------------------
# Run rules
# ---------------------------------------------------------------------------------------------

add_labels({"flagged points": "titik ditandai"})

_RULES: dict[str, tuple[str, str]] = {
    "L": ("beyond the control limits", "di luar batas kendali"),
    "1": ("1 point beyond 3 sigma", "1 titik di luar 3 sigma"),
    "2": ("2 of 3 points beyond 2 sigma on one side", "2 dari 3 titik di luar 2 sigma pada satu sisi"),
    "3": ("4 of 5 points beyond 1 sigma on one side", "4 dari 5 titik di luar 1 sigma pada satu sisi"),
    "4": ("8 points in a row on one side of the centre", "8 titik berturut-turut di satu sisi garis tengah"),
    "N2": ("9 points in a row on one side of the centre", "9 titik berturut-turut di satu sisi garis tengah"),
    "N3": ("6 points in a row steadily rising or falling", "6 titik berturut-turut terus naik atau turun"),
    "N4": ("14 points in a row alternating up and down", "14 titik berturut-turut naik-turun bergantian"),
    "N7": (
        "15 points in a row within 1 sigma (too little variation)",
        "15 titik berturut-turut di dalam 1 sigma (variasi terlalu kecil)",
    ),
    "N8": (
        "8 points in a row beyond 1 sigma on both sides",
        "8 titik berturut-turut di luar 1 sigma di kedua sisi",
    ),
}

_RULE_SETS = {
    "western_electric": ["1", "2", "3", "4"],
    "nelson": ["1", "N2", "N3", "N4", "2", "3", "N7", "N8"],
    "limits": ["1"],
}


def _window(cond: np.ndarray, m: int, k: int) -> np.ndarray:
    """Points that end a window of ``k`` where at least ``m`` satisfy ``cond``."""
    out = np.zeros(cond.size, dtype=bool)
    for i in range(k - 1, cond.size):
        if cond[i - k + 1 : i + 1].sum() >= m and cond[i]:
            out[i] = True
    return out


def _flags(z: np.ndarray, rules: list[str]) -> dict[str, np.ndarray]:
    """Which points break each rule. ``z`` is (value - centre) / sigma."""
    n = z.size
    up, dn = z > 0, z < 0
    out: dict[str, np.ndarray] = {}
    for r in rules:
        if r == "1":
            f = np.abs(z) > 3
        elif r == "2":
            f = _window(z > 2, 2, 3) | _window(z < -2, 2, 3)
        elif r == "3":
            f = _window(z > 1, 4, 5) | _window(z < -1, 4, 5)
        elif r in ("4", "N2"):
            k = 8 if r == "4" else 9
            f = _window(up, k, k) | _window(dn, k, k)
        elif r == "N3":
            d = np.diff(z)
            f = np.zeros(n, dtype=bool)
            f[1:] = _window(d > 0, 5, 5) | _window(d < 0, 5, 5)
        elif r == "N4":
            d = np.sign(np.diff(z))
            alt = np.zeros(n - 1, dtype=bool)
            alt[1:] = d[1:] * d[:-1] < 0
            f = np.zeros(n, dtype=bool)
            f[1:] = _window(alt, 12, 12) if n > 13 else np.zeros(n - 1, dtype=bool)
        elif r == "N7":
            f = _window(np.abs(z) < 1, 15, 15)
        else:  # N8
            f = _window(np.abs(z) > 1, 8, 8)
        out[r] = np.asarray(f, dtype=bool)
    return out


def run_rules(
    values: Any,
    center: float,
    sigma: float | Any,
    rules: str = "western_electric",
    names: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Which points break the Western Electric or Nelson rules.

    Parameters
    ----------
    values : list or array
        The plotted points.
    center : float
        The centre line.
    sigma : float or array
        One standard deviation of a plotted point (the distance from the
        centre line to the upper limit divided by 3). An array allows limits
        that change from point to point, as in a p chart.
    rules : {"western_electric", "nelson", "limits"}
        "western_electric" uses the four Western Electric (1956) rules,
        "nelson" the eight Nelson (1984) rules, "limits" only points beyond
        the 3-sigma limits.
    names : list, optional
        A name for each point.

    Returns
    -------
    pandas.DataFrame
        One row per broken rule: the point, its value and the rule.
    """
    x = numbers(values, "values")
    s = np.broadcast_to(numbers(sigma, "sigma", strictly_positive=True), x.shape)
    rule_list = _RULE_SETS[check_choice(rules, "rules", _RULE_SETS)]
    names_ = labels(x.size, names, "names")
    flags = _flags((x - float(center)) / s, rule_list)
    rows = [
        {"point": names_[i], "position": i + 1, "value": x[i], "rule": r, "description": _RULES[r][0]}
        for r in rule_list
        for i in np.flatnonzero(flags[r])
    ]
    cols = ["point", "position", "value", "rule", "description"]
    return pd.DataFrame(rows, columns=cols).sort_values(["position", "rule"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Reading the data
# ---------------------------------------------------------------------------------------------


def _subgroups(
    data: Any, value: str | None, subgroup: str | None, size: int | None
) -> tuple[list[np.ndarray], list[str]]:
    """Split the data into subgroups: rows of a wide table, a subgroup column, or blocks of ``size``."""
    if isinstance(data, pd.DataFrame):
        if value is not None:
            if value not in data.columns:
                raise KeyError(
                    f"No column called {value!r}. The columns are: {', '.join(map(str, data.columns))}."
                )
            if subgroup is not None:
                if subgroup not in data.columns:
                    raise KeyError(f"No column called {subgroup!r}.")
                groups = []
                names = []
                for key, part in data.groupby(subgroup, sort=False):
                    groups.append(numbers(part[value], f"{value!r} in subgroup {key}"))
                    names.append(str(key))
                return groups, names
            return _blocks(numbers(data[value], repr(value)), size)
        num = data.select_dtypes("number")
        if num.shape[1] == 0:
            raise ValueError("The table has no number columns.")
        if num.shape[1] == 1:
            return _blocks(numbers(num.iloc[:, 0], str(num.columns[0])), size)
        arr = num.to_numpy(dtype=float)
        if np.isnan(arr).any():
            raise ValueError(
                "The measurement table has empty cells. Every subgroup needs the same number of values."
            )
        return list(arr), [str(i) for i in data.index]
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 2:
        if np.isnan(arr).any():
            raise ValueError("The measurement table has empty cells.")
        return list(arr), [str(i + 1) for i in range(arr.shape[0])]
    return _blocks(numbers(arr, "values"), size)


def _blocks(x: np.ndarray, size: int | None) -> tuple[list[np.ndarray], list[str]]:
    if size is None:
        return [x[i : i + 1] for i in range(x.size)], [str(i + 1) for i in range(x.size)]
    k = _check_n(size, 1)
    if x.size % k:
        raise ValueError(
            f"{x.size} values cannot be split into subgroups of {k}; {x.size % k} are left over."
        )
    return [x[i : i + k] for i in range(0, x.size, k)], [str(i // k + 1) for i in range(0, x.size, k)]


def _equal_size(groups: list[np.ndarray], chart: str) -> int:
    sizes = {g.size for g in groups}
    if len(sizes) > 1:
        raise ValueError(
            f"The {chart} needs subgroups of the same size; these range from {min(sizes)} to {max(sizes)}. "
            "Make the subgroups equal, or use one value per subgroup with pm.imr_chart()."
        )
    return sizes.pop()


def _phase1(phase1: int | None, m: int) -> int:
    if phase1 is None:
        return m
    if isinstance(phase1, bool) or not isinstance(phase1, (int, np.integer)) or not 2 <= phase1 <= m:
        raise ValueError(
            f"phase1 must be a whole number from 2 to {m} (the number of subgroups); got {phase1!r}."
        )
    return int(phase1)


# ---------------------------------------------------------------------------------------------
# The shared reading of a chart
# ---------------------------------------------------------------------------------------------

_CHARTS: dict[str, tuple[str, str]] = {
    "xbar": ("X-bar chart (subgroup means)", "Peta X-bar (rata-rata subgrup)"),
    "R": ("R chart (subgroup ranges)", "Peta R (rentang subgrup)"),
    "S": ("S chart (subgroup standard deviations)", "Peta S (simpangan baku subgrup)"),
    "I": ("I chart (individual values)", "Peta I (nilai individu)"),
    "MR": ("MR chart (moving ranges)", "Peta MR (rentang bergerak)"),
    "p": ("p chart (share defective)", "Peta p (proporsi cacat)"),
    "np": ("np chart (number defective)", "Peta np (jumlah unit cacat)"),
    "c": ("c chart (defects per unit)", "Peta c (jumlah cacat per unit)"),
    "u": ("u chart (defects per unit, varying size)", "Peta u (cacat per unit, ukuran berbeda)"),
    "cusum": ("CUSUM chart", "Peta CUSUM"),
    "ewma": ("EWMA chart", "Peta EWMA"),
}


class _Panel:
    """One chart: the points, centre line, limits and the sigma used for run rules."""

    def __init__(
        self,
        kind: str,
        points: np.ndarray,
        center: np.ndarray,
        lcl: np.ndarray,
        ucl: np.ndarray,
        sigma: np.ndarray | None,
        rules: str,
    ) -> None:
        self.kind = kind
        self.points = points
        self.center = center
        self.lcl = lcl
        self.ucl = ucl
        self.sigma = sigma
        self.rules = rules


def _signals(panel: _Panel, names: list[str]) -> pd.DataFrame:
    """Points of one panel that break its rules (or fall outside its limits)."""
    x = panel.points
    if panel.sigma is not None and panel.rules != "limits":
        flags = _flags((x - panel.center) / panel.sigma, _RULE_SETS[panel.rules])
    else:
        flags = {"L": (x > panel.ucl + 1e-12) | (x < panel.lcl - 1e-12)}
    rows = []
    for r, f in flags.items():
        for i in np.flatnonzero(f):
            rows.append(
                {
                    "chart": panel.kind,
                    "subgroup": names[i],
                    "position": i + 1,
                    "value": x[i],
                    "rule": r,
                    "rule_en": _RULES[r][0],
                    "rule_id": _RULES[r][1],
                }
            )
    cols = ["chart", "subgroup", "position", "value", "rule", "rule_en", "rule_id"]
    return pd.DataFrame(rows, columns=cols)


def _const(a: np.ndarray) -> bool:
    return bool(np.allclose(a, a[0]))


def _limits_line(p: _Panel) -> Msg:
    name = M(*_CHARTS[p.kind])
    if _const(p.ucl) and _const(p.lcl):
        return M(
            "{name}: centre {c}, lower limit {l}, upper limit {u}.",
            "{name}: garis tengah {c}, batas bawah {l}, batas atas {u}.",
            name=name,
            c=fmt(p.center[0], 4),
            l=fmt(p.lcl[0], 4),
            u=fmt(p.ucl[0], 4),
        )
    return M(
        "{name}: centre {c}; the limits change with the subgroup size (upper from {u1} to {u2}).",
        "{name}: garis tengah {c}; batas berubah mengikuti ukuran subgrup (batas atas dari {u1} sampai {u2}).",
        name=name,
        c=fmt(float(np.mean(p.center)), 4),
        u1=fmt(float(p.ucl.min()), 4),
        u2=fmt(float(p.ucl.max()), 4),
    )


def _chart_report(
    *,
    method: tuple[str, str],
    about: tuple[str, str],
    panels: list[_Panel],
    names: list[str],
    phase1: int,
    values: dict[str, Any],
    extra_lines: list[Msg] | None = None,
) -> OpsReport:
    m = len(names)
    parts = [_signals(p, names) for p in panels]
    found = [t for t in parts if not t.empty]  # pandas 2.x warns when empty tables join the concat
    signals = pd.concat(found, ignore_index=True) if found else parts[0]
    sig1 = signals[signals["position"] <= phase1]
    sig2 = signals[signals["position"] > phase1]
    points = pd.DataFrame({"subgroup": names})
    for p in panels:
        points[p.kind] = p.points
        points[f"{p.kind}_center"] = p.center
        points[f"{p.kind}_lcl"] = p.lcl
        points[f"{p.kind}_ucl"] = p.ucl
    points["phase"] = np.where(np.arange(m) < phase1, "I", "II")
    points["signal"] = points["subgroup"].isin(signals["subgroup"])
    flagged = list(dict.fromkeys(signals.sort_values("position")["subgroup"]))

    lines: list[Msg] = [_limits_line(p) for p in panels]
    if phase1 < m:
        lines.append(
            M(
                "Limits were set from the first {k} subgroups (Phase I) and used to watch the last {r} (Phase II).",
                "Batas dihitung dari {k} subgrup pertama (Fase I) lalu dipakai untuk memantau {r} subgrup terakhir (Fase II).",
                k=phase1,
                r=m - phase1,
            )
        )
    lines += extra_lines or []
    sections = [Section(("Control limits", "Batas kendali"), list(lines))]
    if len(signals):
        tab = signals[["chart", "subgroup", "value", "rule"]]
        legend = [
            M("Rule {r}: {d_en}.", "Aturan {r}: {d_id}.", r=r, d_en=_RULES[r][0], d_id=_RULES[r][1])
            for r in dict.fromkeys(signals["rule"])
        ]
        sections.append(
            Section(
                ("Points that need a look", "Titik yang perlu diperiksa"),
                [M("{n} point(s) break a rule.", "{n} titik melanggar aturan.", n=len(flagged)), *legend],
                table=tab,
                table_id_columns={"chart": "peta", "subgroup": "subgrup", "value": "nilai", "rule": "aturan"},
                digits=4,
            )
        )
    values = dict(values)
    values.update({"signals": len(flagged), "out_of_control": flagged, "subgroups": m})
    check = _control_check(len(sig1), len(sig2), flagged, phase1 < m)
    tables = {"points": points, "signals": signals.drop(columns=["rule_id"])}

    def plot(ax: Any, language: str) -> None:
        _plot_panels(ax, panels, names, signals, language, phase1)

    return ops_report(
        method=method,
        about=about,
        sections=sections,
        values=values,
        tables=tables,
        results=[check],
        plotter=plot,
    )


def _control_check(n1: int, n2: int, flagged: list[str], monitoring: bool) -> Result:
    shown = ", ".join(flagged[:8]) + ("..." if len(flagged) > 8 else "")
    if not flagged:
        return ops_check(
            key="control_chart",
            name=M("Is the process stable?", "Apakah proses stabil?"),
            checks=M(
                "Whether any point falls outside the control limits or forms an unusual pattern.",
                "Apakah ada titik di luar batas kendali atau membentuk pola yang tidak wajar.",
            ),
            verdict=M(
                "Yes. Every point is inside the limits and no unusual pattern was found.",
                "Ya. Semua titik di dalam batas dan tidak ada pola yang tidak wajar.",
            ),
            meaning=M(
                "The ups and downs are only the usual noise of the process, so the process is in statistical control.",
                "Naik-turunnya hanya variasi biasa dari proses, jadi proses terkendali secara statistik.",
            ),
            next_step=M(
                "Keep these limits to watch new data. To see whether the process meets the specification, run pm.capability(...).",
                "Simpan batas ini untuk memantau data baru. Untuk melihat apakah proses memenuhi spesifikasi, jalankan pm.capability(...).",
            ),
            statistic=0.0,
            problem=False,
            statistic_name="flagged points",
            outcome="stable",
        )
    where = (
        M("in the monitoring phase (Phase II)", "pada fase pemantauan (Fase II)")
        if monitoring and n1 == 0
        else M("in the data", "dalam data")
    )
    return ops_check(
        key="control_chart",
        name=M("Is the process stable?", "Apakah proses stabil?"),
        checks=M(
            "Whether any point falls outside the control limits or forms an unusual pattern.",
            "Apakah ada titik di luar batas kendali atau membentuk pola yang tidak wajar.",
        ),
        verdict=M(
            "No. {n} subgroup(s) {where} show a special cause: {list}.",
            "Tidak. {n} subgrup {where} menunjukkan penyebab khusus: {list}.",
            n=len(flagged),
            where=where,
            list=shown,
        ),
        meaning=M(
            "Something unusual happened at these points (for example a new batch of material, a machine setting, "
            "an operator change or a measuring error). The process is not in statistical control.",
            "Ada kejadian tidak biasa pada titik-titik ini (misalnya bahan baku baru, setelan mesin, pergantian "
            "operator atau salah ukur). Proses tidak terkendali secara statistik.",
        ),
        next_step=M(
            "Look up what happened at each flagged point and fix the cause. If you find it, leave those points out and "
            "recompute the limits. Do not judge capability until the process is stable.",
            "Cari tahu apa yang terjadi pada setiap titik yang ditandai lalu perbaiki penyebabnya. Jika ketemu, "
            "keluarkan titik itu dan hitung ulang batasnya. Jangan menilai kapabilitas sebelum proses stabil.",
        ),
        statistic=float(len(flagged)),
        problem=True,
        statistic_name="flagged points",
        outcome="special_cause",
        details={"phase1_signals": n1, "phase2_signals": n2},
    )


def _plot_panels(
    ax: Any, panels: list[_Panel], names: list[str], signals: pd.DataFrame, language: str, phase1: int
) -> None:
    """Draw the first panel (the location chart) with limits and flagged points."""
    p = panels[0]
    x = np.arange(1, p.points.size + 1)
    ax.plot(x, p.points, marker="o", color="#1f4e79", linewidth=1)
    ax.step(x, p.ucl, where="mid", color="#b45309", linestyle="--")
    ax.step(x, p.lcl, where="mid", color="#b45309", linestyle="--")
    ax.step(x, p.center, where="mid", color="#047857")
    bad = signals[signals["chart"] == p.kind]["position"].to_numpy(dtype=int)
    if bad.size:
        ax.plot(bad, p.points[bad - 1], "o", color="#dc2626", markersize=9, fillstyle="none")
    if phase1 < p.points.size:
        ax.axvline(phase1 + 0.5, color="grey", linestyle=":")
    ax.set_title(_CHARTS[p.kind][1 if language == "id" else 0])
    ax.set_xlabel("Subgrup" if language == "id" else "Subgroup")


# ---------------------------------------------------------------------------------------------
# Variables charts
# ---------------------------------------------------------------------------------------------

_ABOUT_VAR = (
    "Shows whether a measured quality (a length, weight or time) stays stable over time. The X-bar chart "
    "watches the average and the second chart watches the spread.",
    "Menunjukkan apakah ukuran mutu (panjang, berat atau waktu) tetap stabil dari waktu ke waktu. Peta X-bar "
    "memantau rata-rata dan peta kedua memantau sebaran.",
)


def _known(center: float | None, sigma: float | None) -> tuple[float | None, float | None]:
    c = None if center is None else float(center)
    s = None if sigma is None else positive(sigma, "sigma")
    return c, s


def xbar_r_chart(
    data: Any,
    value: str | None = None,
    subgroup: str | None = None,
    size: int | None = None,
    phase1: int | None = None,
    center: float | None = None,
    sigma: float | None = None,
    rules: str = "western_electric",
) -> OpsReport:
    """X-bar and R charts for measurements taken in small subgroups (2 to 10 per subgroup).

    Parameters
    ----------
    data : DataFrame or array
        A wide table with one row per subgroup and one column per measurement;
        or a long table with ``value`` (and ``subgroup``) columns; or a list of
        values with ``size``.
    value, subgroup : str, optional
        Column names for long data.
    size : int, optional
        Subgroup size when the values are listed one after another.
    phase1 : int, optional
        Use only the first ``phase1`` subgroups to set the limits (Phase I),
        then watch the rest against them (Phase II).
    center, sigma : float, optional
        Known process mean and standard deviation (a standard), instead of
        estimating them from the data.
    rules : {"western_electric", "nelson", "limits"}

    Returns
    -------
    OpsReport
        ``values`` has "center", "sigma", "ucl", "lcl", "r_bar", "signals" and
        "out_of_control"; ``tables["points"]`` has every plotted point.

    Notes
    -----
    sigma is estimated as R-bar / d2 (Montgomery, 2019, sec. 6.2), as in
    ``qcc::qcc(type = "xbar")``.
    """
    groups, names = _subgroups(data, value, subgroup, size)
    n = _equal_size(groups, "X-bar R chart")
    _check_n(n, 2, 25)
    k = _phase1(phase1, len(groups))
    means = np.array([g.mean() for g in groups])
    ranges = np.array([np.ptp(g) for g in groups])
    c0, s0 = _known(center, sigma)
    rbar = float(ranges[:k].mean()) if s0 is None else s0 * _d2(n)
    sig = rbar / _d2(n)
    xbb = float(means[:k].mean()) if c0 is None else c0
    m = len(groups)
    se = sig / np.sqrt(n)
    one = np.ones(m)
    pan_x = _Panel("xbar", means, xbb * one, (xbb - 3 * se) * one, (xbb + 3 * se) * one, se * one, rules)
    d3 = _d3(n) * sig
    pan_r = _Panel(
        "R", ranges, rbar * one, max(0.0, rbar - 3 * d3) * one, (rbar + 3 * d3) * one, None, "limits"
    )
    return _chart_report(
        method=("X-bar and R control charts", "Peta kendali X-bar dan R"),
        about=_ABOUT_VAR,
        panels=[pan_x, pan_r],
        names=names,
        phase1=k,
        values={
            "center": xbb,
            "sigma": sig,
            "lcl": xbb - 3 * se,
            "ucl": xbb + 3 * se,
            "r_bar": rbar,
            "r_lcl": max(0.0, rbar - 3 * d3),
            "r_ucl": rbar + 3 * d3,
            "n": n,
        },
        extra_lines=[
            M(
                "Process standard deviation estimated as R-bar / d2 = {s} (d2 = {d2} for n = {n}).",
                "Simpangan baku proses diperkirakan R-bar / d2 = {s} (d2 = {d2} untuk n = {n}).",
                s=fmt(sig, 4),
                d2=fmt(_d2(n), 3),
                n=n,
            )
        ],
    )


def xbar_s_chart(
    data: Any,
    value: str | None = None,
    subgroup: str | None = None,
    size: int | None = None,
    phase1: int | None = None,
    center: float | None = None,
    sigma: float | None = None,
    rules: str = "western_electric",
) -> OpsReport:
    """X-bar and S charts, for subgroups of more than about 10 measurements.

    Same inputs as :func:`xbar_r_chart`. sigma is estimated as S-bar / c4
    (Montgomery, 2019, sec. 6.3), as in ``qcc::qcc(type = "xbar", std.dev = "UWAVE-SD")``
    with equal subgroups.
    """
    groups, names = _subgroups(data, value, subgroup, size)
    n = _equal_size(groups, "X-bar S chart")
    _check_n(n, 2, 100)
    k = _phase1(phase1, len(groups))
    means = np.array([g.mean() for g in groups])
    sds = np.array([g.std(ddof=1) for g in groups])
    c0, s0 = _known(center, sigma)
    c4 = _c4(n)
    sbar = float(sds[:k].mean()) if s0 is None else s0 * c4
    sig = sbar / c4
    xbb = float(means[:k].mean()) if c0 is None else c0
    m = len(groups)
    se = sig / np.sqrt(n)
    one = np.ones(m)
    pan_x = _Panel("xbar", means, xbb * one, (xbb - 3 * se) * one, (xbb + 3 * se) * one, se * one, rules)
    w = 3 * sig * np.sqrt(1 - c4**2)
    pan_s = _Panel("S", sds, sbar * one, max(0.0, sbar - w) * one, (sbar + w) * one, None, "limits")
    return _chart_report(
        method=("X-bar and S control charts", "Peta kendali X-bar dan S"),
        about=_ABOUT_VAR,
        panels=[pan_x, pan_s],
        names=names,
        phase1=k,
        values={
            "center": xbb,
            "sigma": sig,
            "lcl": xbb - 3 * se,
            "ucl": xbb + 3 * se,
            "s_bar": sbar,
            "s_lcl": max(0.0, sbar - w),
            "s_ucl": sbar + w,
            "n": n,
        },
        extra_lines=[
            M(
                "Process standard deviation estimated as S-bar / c4 = {s} (c4 = {c4} for n = {n}).",
                "Simpangan baku proses diperkirakan S-bar / c4 = {s} (c4 = {c4} untuk n = {n}).",
                s=fmt(sig, 4),
                c4=fmt(c4, 4),
                n=n,
            )
        ],
    )


def imr_chart(
    data: Any,
    value: str | None = None,
    phase1: int | None = None,
    center: float | None = None,
    sigma: float | None = None,
    rules: str = "western_electric",
) -> OpsReport:
    """Individuals and moving range (I-MR) charts, for one measurement at a time.

    Use it when each value stands alone: one batch a day, one reading per
    hour, a monthly figure.

    Notes
    -----
    sigma is estimated as MR-bar / d2(2) = MR-bar / 1.128 (Montgomery, 2019,
    sec. 6.4), as ``qcc::qcc(type = "xbar.one")``.
    """
    x = _individuals(data, value)
    k = _phase1(phase1, x.size)
    mr = np.abs(np.diff(x))
    c0, s0 = _known(center, sigma)
    mrbar = float(mr[: k - 1].mean()) if s0 is None else s0 * _d2(2)
    sig = mrbar / _d2(2)
    xb = float(x[:k].mean()) if c0 is None else c0
    m = x.size
    one = np.ones(m)
    names = [str(i + 1) for i in range(m)]
    pan_i = _Panel("I", x, xb * one, (xb - 3 * sig) * one, (xb + 3 * sig) * one, sig * one, rules)
    mr_full = np.concatenate([[np.nan], mr])
    d3 = _d3(2) * sig
    pan_mr = _Panel(
        "MR", np.nan_to_num(mr_full, nan=mrbar), mrbar * one, 0 * one, (mrbar + 3 * d3) * one, None, "limits"
    )
    rep = _chart_report(
        method=(
            "Individuals and moving range (I-MR) charts",
            "Peta kendali individu dan rentang bergerak (I-MR)",
        ),
        about=(
            "Shows whether single measurements stay stable over time. The I chart watches each value and the MR "
            "chart watches the jump from one value to the next.",
            "Menunjukkan apakah pengukuran tunggal tetap stabil dari waktu ke waktu. Peta I memantau setiap nilai "
            "dan peta MR memantau lompatan dari satu nilai ke nilai berikutnya.",
        ),
        panels=[pan_i, pan_mr],
        names=names,
        phase1=k,
        values={
            "center": xb,
            "sigma": sig,
            "lcl": xb - 3 * sig,
            "ucl": xb + 3 * sig,
            "mr_bar": mrbar,
            "mr_ucl": mrbar + 3 * d3,
        },
        extra_lines=[
            M(
                "Process standard deviation estimated as MR-bar / 1.128 = {s}.",
                "Simpangan baku proses diperkirakan MR-bar / 1,128 = {s}.",
                s=fmt(sig, 4),
            )
        ],
    )
    rep.tables["points"].loc[0, "MR"] = np.nan
    return rep


def _individuals(data: Any, value: str | None) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        if value is None:
            num = data.select_dtypes("number")
            if num.shape[1] != 1:
                raise ValueError("Name the column to chart with value='...'.")
            return numbers(num.iloc[:, 0], str(num.columns[0]), min_size=3)
        if value not in data.columns:
            raise KeyError(f"No column called {value!r}.")
        return numbers(data[value], repr(value), min_size=3)
    return numbers(data, "values", min_size=3)


# ---------------------------------------------------------------------------------------------
# Attribute charts
# ---------------------------------------------------------------------------------------------


def _counts(counts: Any, name: str) -> np.ndarray:
    c = numbers(counts, name, min_size=2, nonnegative=True)
    if not np.allclose(c, np.round(c)):
        raise ValueError(f"{name} must be whole numbers (counts).")
    return c


def _sizes(sizes: Any, m: int, name: str = "sizes") -> np.ndarray:
    s = np.broadcast_to(numbers(sizes, name, strictly_positive=True), (m,)).astype(float)
    return s


def p_chart(
    defectives: Any,
    sizes: Any,
    phase1: int | None = None,
    p: float | None = None,
    rules: str = "western_electric",
    names: Sequence[Any] | None = None,
) -> OpsReport:
    """p chart: the share of defective items in each sample (sample sizes may differ).

    Parameters
    ----------
    defectives : list of int
        Number of defective items in each sample.
    sizes : int or list of int
        Number of items inspected in each sample.
    p : float, optional
        A known (standard) share defective, instead of estimating it.

    Notes
    -----
    Centre p-bar = total defectives / total inspected; limits
    p-bar +/- 3 sqrt(p-bar (1 - p-bar) / n_i), with the lower limit stopped at 0
    (Montgomery, 2019, sec. 7.2), as ``qcc::qcc(type = "p")``.
    """
    d = _counts(defectives, "defectives")
    n = _sizes(sizes, d.size)
    if (d > n).any():
        raise ValueError("A sample has more defectives than items inspected.")
    k = _phase1(phase1, d.size)
    pbar = float(d[:k].sum() / n[:k].sum()) if p is None else _prob(p, "p")
    if pbar in (0.0, 1.0):
        raise ValueError("The share defective is 0 or 1 in the data, so no limits can be set.")
    se = np.sqrt(pbar * (1 - pbar) / n)
    one = np.ones(d.size)
    pan = _Panel(
        "p", d / n, pbar * one, np.maximum(0, pbar - 3 * se), np.minimum(1, pbar + 3 * se), se, rules
    )
    return _chart_report(
        method=("p control chart", "Peta kendali p"),
        about=(
            "Shows whether the share of defective items stays stable from sample to sample.",
            "Menunjukkan apakah proporsi barang cacat tetap stabil dari sampel ke sampel.",
        ),
        panels=[pan],
        names=labels(d.size, names, "names"),
        phase1=k,
        values={"center": pbar, "lcl": pan.lcl.tolist(), "ucl": pan.ucl.tolist()},
    )


def np_chart(
    defectives: Any,
    size: int,
    phase1: int | None = None,
    p: float | None = None,
    rules: str = "western_electric",
    names: Sequence[Any] | None = None,
) -> OpsReport:
    """np chart: the number of defective items when every sample has the same size.

    Limits n p-bar +/- 3 sqrt(n p-bar (1 - p-bar)), as ``qcc::qcc(type = "np")``.
    """
    d = _counts(defectives, "defectives")
    n = positive(size, "size")
    if (d > n).any():
        raise ValueError("A sample has more defectives than its size.")
    k = _phase1(phase1, d.size)
    pbar = float(d[:k].sum() / (n * k)) if p is None else _prob(p, "p")
    if pbar in (0.0, 1.0):
        raise ValueError("The share defective is 0 or 1 in the data, so no limits can be set.")
    c = n * pbar
    s = np.sqrt(n * pbar * (1 - pbar))
    one = np.ones(d.size)
    pan = _Panel("np", d, c * one, max(0.0, c - 3 * s) * one, min(n, c + 3 * s) * one, s * one, rules)
    return _chart_report(
        method=("np control chart", "Peta kendali np"),
        about=(
            "Shows whether the number of defective items per sample (all samples the same size) stays stable.",
            "Menunjukkan apakah jumlah barang cacat per sampel (ukuran sampel sama) tetap stabil.",
        ),
        panels=[pan],
        names=labels(d.size, names, "names"),
        phase1=k,
        values={"center": c, "lcl": max(0.0, c - 3 * s), "ucl": min(n, c + 3 * s), "p_bar": pbar},
    )


def c_chart(
    defects: Any,
    phase1: int | None = None,
    c: float | None = None,
    rules: str = "western_electric",
    names: Sequence[Any] | None = None,
) -> OpsReport:
    """c chart: the number of defects found on each unit (or in each equal-size area or time).

    Limits c-bar +/- 3 sqrt(c-bar), as ``qcc::qcc(type = "c")``.
    """
    d = _counts(defects, "defects")
    k = _phase1(phase1, d.size)
    cbar = float(d[:k].mean()) if c is None else positive(c, "c")
    if cbar == 0:
        raise ValueError("No defects at all in the data, so no limits can be set.")
    s = np.sqrt(cbar)
    one = np.ones(d.size)
    pan = _Panel("c", d, cbar * one, max(0.0, cbar - 3 * s) * one, (cbar + 3 * s) * one, s * one, rules)
    return _chart_report(
        method=("c control chart", "Peta kendali c"),
        about=(
            "Shows whether the number of defects per unit stays stable.",
            "Menunjukkan apakah jumlah cacat per unit tetap stabil.",
        ),
        panels=[pan],
        names=labels(d.size, names, "names"),
        phase1=k,
        values={"center": cbar, "lcl": max(0.0, cbar - 3 * s), "ucl": cbar + 3 * s},
    )


def u_chart(
    defects: Any,
    sizes: Any,
    phase1: int | None = None,
    u: float | None = None,
    rules: str = "western_electric",
    names: Sequence[Any] | None = None,
) -> OpsReport:
    """u chart: defects per unit when the number of units inspected changes.

    Limits u-bar +/- 3 sqrt(u-bar / n_i), as ``qcc::qcc(type = "u")``.
    """
    d = _counts(defects, "defects")
    n = _sizes(sizes, d.size)
    k = _phase1(phase1, d.size)
    ubar = float(d[:k].sum() / n[:k].sum()) if u is None else positive(u, "u")
    if ubar == 0:
        raise ValueError("No defects at all in the data, so no limits can be set.")
    se = np.sqrt(ubar / n)
    one = np.ones(d.size)
    pan = _Panel("u", d / n, ubar * one, np.maximum(0, ubar - 3 * se), ubar + 3 * se, se, rules)
    return _chart_report(
        method=("u control chart", "Peta kendali u"),
        about=(
            "Shows whether the number of defects per unit stays stable when the amount inspected changes.",
            "Menunjukkan apakah jumlah cacat per unit tetap stabil saat jumlah yang diperiksa berubah.",
        ),
        panels=[pan],
        names=labels(d.size, names, "names"),
        phase1=k,
        values={"center": ubar, "lcl": pan.lcl.tolist(), "ucl": pan.ucl.tolist()},
    )


def _prob(x: Any, name: str) -> float:
    from ._ops_core import probability

    return probability(x, name)


# ---------------------------------------------------------------------------------------------
# CUSUM and EWMA
# ---------------------------------------------------------------------------------------------


def _target_sigma(x: np.ndarray, target: float | None, sigma: float | None) -> tuple[float, float]:
    mu = float(x.mean()) if target is None else float(target)
    s = float(np.abs(np.diff(x)).mean() / _d2(2)) if sigma is None else positive(sigma, "sigma")
    if s == 0:
        raise ValueError("All values are the same, so the spread is zero. Give sigma=... yourself.")
    return mu, s


def cusum_chart(
    data: Any,
    target: float | None = None,
    sigma: float | None = None,
    k: float = 0.5,
    h: float = 5.0,
    value: str | None = None,
) -> OpsReport:
    """Tabular CUSUM chart: catches small, lasting shifts in the mean faster than a Shewhart chart.

    Parameters
    ----------
    data : list, array or DataFrame
        Individual values (or subgroup means, with ``sigma`` set to their
        standard error).
    target : float, optional
        The mean the process should run at. By default the data mean.
    sigma : float, optional
        Process standard deviation. By default MR-bar / 1.128.
    k : float, default 0.5
        Allowance, in sigma units (half the shift you want to catch).
    h : float, default 5
        Decision interval, in sigma units.

    Notes
    -----
    C+_i = max(0, x_i - (target + K) + C+_{i-1}) and
    C-_i = max(0, (target - K) - x_i + C-_{i-1}), with K = k sigma and H = h sigma
    (Montgomery, 2019, sec. 9.1), as ``qcc::cusum(se.shift = 2k, decision.interval = h)``.
    """
    x = _individuals(data, value)
    mu, s = _target_sigma(x, target, sigma)
    kk, hh = positive(k, "k") * s, positive(h, "h") * s
    cp = np.zeros(x.size)
    cm = np.zeros(x.size)
    up = lo = 0.0
    for i, xi in enumerate(x):
        up = max(0.0, xi - (mu + kk) + up)
        lo = max(0.0, (mu - kk) - xi + lo)
        cp[i], cm[i] = up, lo
    names = [str(i + 1) for i in range(x.size)]
    one = np.ones(x.size)
    pan_up = _Panel("cusum", cp, 0 * one, -hh * one, hh * one, None, "limits")
    pan_lo = _Panel("cusum", -cm, 0 * one, -hh * one, hh * one, None, "limits")
    rep = _chart_report(
        method=("CUSUM control chart", "Peta kendali CUSUM"),
        about=(
            "Adds up how far each value is from the target. Small shifts that a normal chart misses build up "
            "until the sum crosses the decision line.",
            "Menjumlahkan selisih setiap nilai dari target. Pergeseran kecil yang terlewat oleh peta biasa "
            "terkumpul sampai jumlahnya melewati garis keputusan.",
        ),
        panels=[pan_up, pan_lo],
        names=names,
        phase1=x.size,
        values={"target": mu, "sigma": s, "K": kk, "H": hh, "c_plus": cp.tolist(), "c_minus": cm.tolist()},
        extra_lines=[
            M(
                "Target {mu}, sigma {s}, allowance K = {k}, decision interval H = {h}.",
                "Target {mu}, sigma {s}, kelonggaran K = {k}, interval keputusan H = {h}.",
                mu=fmt(mu, 4),
                s=fmt(s, 4),
                k=fmt(kk, 4),
                h=fmt(hh, 4),
            )
        ],
    )
    rep.sections[0].lines = rep.sections[0].lines[2:]
    rep.tables["points"] = pd.DataFrame({"subgroup": names, "value": x, "c_plus": cp, "c_minus": cm, "H": hh})
    return rep


def ewma_chart(
    data: Any,
    target: float | None = None,
    sigma: float | None = None,
    lam: float = 0.2,
    L: float = 3.0,  # noqa: N803 - the usual symbol
    value: str | None = None,
) -> OpsReport:
    """EWMA chart: a smoothed average that is sensitive to small shifts in the mean.

    Parameters
    ----------
    lam : float, default 0.2
        Weight of the newest value (0 < lam <= 1). Smaller catches smaller shifts.
    L : float, default 3
        Width of the limits in sigma units.

    Notes
    -----
    z_i = lam x_i + (1 - lam) z_{i-1}, z_0 = target; limits
    target +/- L sigma sqrt(lam / (2 - lam) (1 - (1 - lam)^(2i))) (Montgomery,
    2019, sec. 9.2), as ``qcc::ewma(lambda = lam, nsigmas = L)``.
    """
    x = _individuals(data, value)
    mu, s = _target_sigma(x, target, sigma)
    lam_ = float(lam)
    if not 0 < lam_ <= 1:
        raise ValueError(f"lam must be above 0 and at most 1; got {lam!r}.")
    L_ = positive(L, "L")
    z = np.zeros(x.size)
    prev = mu
    for i, xi in enumerate(x):
        prev = lam_ * xi + (1 - lam_) * prev
        z[i] = prev
    steps = np.arange(1, x.size + 1)
    se = s * np.sqrt(lam_ / (2 - lam_) * (1 - (1 - lam_) ** (2 * steps)))
    one = np.ones(x.size)
    pan = _Panel("ewma", z, mu * one, np.asarray(mu - L_ * se), np.asarray(mu + L_ * se), None, "limits")
    return _chart_report(
        method=("EWMA control chart", "Peta kendali EWMA"),
        about=(
            "Follows a smoothed average that gives the newest value the most weight, so small lasting shifts show up.",
            "Mengikuti rata-rata yang dihaluskan dengan bobot terbesar pada nilai terbaru, sehingga pergeseran kecil yang menetap terlihat.",
        ),
        panels=[pan],
        names=[str(v) for v in steps],
        phase1=x.size,
        values={"target": mu, "sigma": s, "lambda": lam_, "L": L_, "ewma": z.tolist()},
    )


# ---------------------------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------------------------

_KINDS = ("auto", "xbar_r", "xbar_s", "imr", "p", "np", "c", "u", "cusum", "ewma")


def control_chart(
    data: Any,
    chart: str = "auto",
    value: str | None = None,
    subgroup: str | None = None,
    size: int | None = None,
    sizes: Any = None,
    **options: Any,
) -> OpsReport:
    """Draw the right control chart in one call.

    Parameters
    ----------
    data : DataFrame, list or array
        Measurements, or counts for "p", "np", "c" and "u".
    chart : str, default "auto"
        "auto" picks from the subgroup size: 1 value -> I-MR, 2 to 10 ->
        X-bar R, more -> X-bar S. Or name one: "xbar_r", "xbar_s", "imr",
        "p", "np", "c", "u", "cusum", "ewma".
    value, subgroup, size : optional
        How to read measurements (see :func:`xbar_r_chart`).
    sizes : int or list, optional
        Sample sizes for "p", "np" and "u" charts.
    **options
        Passed on to the chart (for example ``phase1=20`` or ``rules="nelson"``).

    Examples
    --------
    >>> import plainmetrics as pm
    >>> pm.control_chart([[10.1, 9.9, 10.0], [10.2, 10.0, 9.8], [9.9, 10.1, 10.3]])  # doctest: +SKIP
    """
    kind = check_choice(chart, "chart", _KINDS)
    counts = kind in ("p", "np", "c", "u")
    if counts:
        series = data[value] if isinstance(data, pd.DataFrame) and value is not None else data
        if kind in ("p", "np", "u") and sizes is None:
            raise ValueError(
                f"A {kind} chart needs sizes=... (how many items were inspected in each sample)."
            )
        if kind == "p":
            return p_chart(series, sizes, **options)
        if kind == "np":
            return np_chart(series, sizes, **options)
        if kind == "u":
            return u_chart(series, sizes, **options)
        return c_chart(series, **options)
    if kind in ("cusum", "ewma"):
        fn = cusum_chart if kind == "cusum" else ewma_chart
        return fn(data, value=value, **options)
    if kind == "auto":
        groups, _ = _subgroups(data, value, subgroup, size)
        n = max(g.size for g in groups)
        kind = "imr" if n == 1 else ("xbar_r" if n <= 10 else "xbar_s")
    if kind == "imr":
        if isinstance(data, pd.DataFrame) and value is None and subgroup is None:
            num = data.select_dtypes("number")
            if num.shape[1] == 1:
                return imr_chart(num.iloc[:, 0], **options)
        return imr_chart(data, value=value, **options)
    fn2 = xbar_r_chart if kind == "xbar_r" else xbar_s_chart
    return fn2(data, value=value, subgroup=subgroup, size=size, **options)


# ---------------------------------------------------------------------------------------------
# Operating characteristic and average run length
# ---------------------------------------------------------------------------------------------


def chart_arl(n: int = 5, L: float = 3.0, shifts: Sequence[float] | None = None) -> OpsReport:  # noqa: N803
    """How fast an X-bar chart catches a shift in the mean: the OC curve and average run length.

    Parameters
    ----------
    n : int, default 5
        Subgroup size.
    L : float, default 3
        Width of the limits in sigma units.
    shifts : list of float, optional
        Shifts of the mean, in process standard deviations. By default 0 to 3.

    Returns
    -------
    OpsReport
        ``tables["arl"]`` with beta (chance of missing the shift on one
        subgroup) and ARL = 1 / (1 - beta) (Montgomery, 2019, sec. 6.2.6).
        With no shift the ARL is about 370 for 3-sigma limits.
    """
    nn = _check_n(n, 1, 1000)
    LL = positive(L, "L")
    ks = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3] if shifts is None else list(shifts)
    rows = []
    for k in ks:
        kf = float(k)
        beta = float(stats.norm.cdf(LL - kf * np.sqrt(nn)) - stats.norm.cdf(-LL - kf * np.sqrt(nn)))
        arl = 1 / (1 - beta) if beta < 1 else float("inf")
        rows.append({"shift": kf, "beta": beta, "detect_prob": 1 - beta, "arl": arl})
    tab = pd.DataFrame(rows)
    arl0 = float(1 / (2 * stats.norm.sf(LL)))
    one = tab[tab["shift"] == 1.0]
    lines = [
        M(
            "When nothing changes, a false alarm comes on average every {a} subgroups.",
            "Saat tidak ada perubahan, alarm palsu muncul rata-rata setiap {a} subgrup.",
            a=fmt(arl0, 0),
        )
    ]
    if len(one):
        lines.append(
            M(
                "A shift of 1 standard deviation is caught on average after {a} subgroups of {n}.",
                "Pergeseran 1 simpangan baku terdeteksi rata-rata setelah {a} subgrup berukuran {n}.",
                a=fmt(float(one["arl"].iloc[0]), 1),
                n=nn,
            )
        )
    lines.append(
        M(
            "To catch small shifts sooner, take larger subgroups or use pm.cusum_chart() or pm.ewma_chart().",
            "Untuk mendeteksi pergeseran kecil lebih cepat, perbesar subgrup atau pakai pm.cusum_chart() atau pm.ewma_chart().",
        )
    )

    def plot(ax: Any, language: str) -> None:
        ax.plot(tab["shift"], tab["beta"], marker="o")
        ax.set_xlabel("Pergeseran (sigma)" if language == "id" else "Shift (sigma)")
        ax.set_ylabel("beta")
        ax.set_title("Kurva OC" if language == "id" else "OC curve")

    return ops_report(
        method=("Average run length of an X-bar chart", "Average run length peta X-bar"),
        about=(
            "Shows how likely the chart is to miss a shift of the mean, and how many subgroups pass before it signals.",
            "Menunjukkan seberapa besar peluang peta melewatkan pergeseran rata-rata, dan berapa subgrup lewat sebelum ada sinyal.",
        ),
        sections=[
            Section(
                ("Average run length", "Average run length"),
                list(lines),
                table=tab,
                table_id_columns={"shift": "pergeseran", "detect_prob": "peluang_deteksi"},
                digits=4,
            )
        ],
        values={"arl0": arl0, "n": nn, "L": LL},
        tables={"arl": tab},
        plotter=plot,
    )


# ---------------------------------------------------------------------------------------------
# Pareto
# ---------------------------------------------------------------------------------------------


def pareto(counts: Any, names: Sequence[Any] | None = None, cutoff: float = 0.8) -> OpsReport:
    """Pareto analysis: which few causes make up most of the problems.

    Parameters
    ----------
    counts : dict, Series or list
        How often each cause (defect type, reason for downtime, complaint)
        happened. A dict or Series supplies the names too.
    names : list, optional
        Cause names when ``counts`` is a plain list.
    cutoff : float, default 0.8
        The "vital few" are the causes that together reach this share.
    """
    if isinstance(counts, dict):
        names, counts = list(counts.keys()), list(counts.values())
    elif isinstance(counts, pd.Series):
        names, counts = list(counts.index), counts.to_numpy()
    c = numbers(counts, "counts", nonnegative=True, min_size=2)
    nm = labels(c.size, names, "names")
    cut = float(cutoff)
    if not 0 < cut < 1:
        raise ValueError("cutoff must be between 0 and 1, for example 0.8.")
    total = c.sum()
    if total == 0:
        raise ValueError("All counts are zero.")
    order = np.argsort(-c, kind="stable")
    tab = pd.DataFrame({"cause": [nm[i] for i in order], "count": c[order]})
    tab["percent"] = 100 * tab["count"] / total
    tab["cumulative_percent"] = tab["percent"].cumsum()
    vital_n = int(np.searchsorted(tab["cumulative_percent"].to_numpy(), cut * 100 - 1e-9) + 1)
    vital = tab["cause"].iloc[:vital_n].tolist()
    share = float(tab["cumulative_percent"].iloc[vital_n - 1])
    lines = [
        M(
            "{k} of {n} causes ({causes}) make up {s}% of all cases.",
            "{k} dari {n} penyebab ({causes}) mencakup {s}% dari semua kasus.",
            k=vital_n,
            n=c.size,
            causes=", ".join(vital),
            s=fmt(share, 1),
        ),
        M(
            "Start improvement work with these causes: fixing them removes the most problems.",
            "Mulailah perbaikan dari penyebab ini: memperbaikinya menghilangkan masalah paling banyak.",
        ),
    ]

    def plot(ax: Any, language: str) -> None:
        ax.bar(tab["cause"], tab["count"], color="#1f4e79")
        ax2 = ax.twinx()
        ax2.plot(tab["cause"], tab["cumulative_percent"], color="#b45309", marker="o")
        ax2.set_ylim(0, 105)
        ax.set_title("Diagram Pareto" if language == "id" else "Pareto chart")

    return ops_report(
        method=("Pareto analysis", "Analisis Pareto"),
        about=(
            "Sorts the causes from most to least common, to find the vital few that cause most problems (the 80/20 rule).",
            "Mengurutkan penyebab dari yang paling sering ke yang paling jarang, untuk menemukan sedikit penyebab yang "
            "menimbulkan sebagian besar masalah (aturan 80/20).",
        ),
        sections=[
            Section(
                ("Vital few", "Penyebab utama"),
                list(lines),
                table=tab,
                table_id_columns={
                    "cause": "penyebab",
                    "count": "jumlah",
                    "percent": "persen",
                    "cumulative_percent": "persen_kumulatif",
                },
                digits=1,
            )
        ],
        values={"vital_few": vital, "vital_share": share, "total": float(total)},
        tables={"pareto": tab},
        plotter=plot,
    )
