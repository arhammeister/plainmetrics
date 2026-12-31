"""Process capability and Six Sigma numbers (added in 0.5.0).

Capability answers a different question from a control chart: not "is the
process stable?" but "does a stable process make parts inside the
specification?".

- :func:`capability` - Cp, Cpk, Pp, Ppk and Cpm with confidence intervals,
  expected parts per million outside the limits and the sigma level, for
  normal or non-normal data.
- :func:`dpmo` - defects per million opportunities and the sigma level, for
  counted defects.

Formulas follow Montgomery, *Introduction to Statistical Quality Control*
(8th ed., 2019), ch. 8, and match ``qcc::process.capability`` (normal data)
and Minitab's capability analysis (overall indices); the percentile method
for non-normal data follows ISO 22514-2 / Clements (1989).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._advice_core import Msg
from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, ops_check, ops_report, positive
from ._result import Result

__all__ = ["capability", "dpmo", "sigma_level"]

add_labels({"Cpk": "Cpk", "Ppk": "Ppk", "DPMO": "DPMO"})

_SHIFT = 1.5


def sigma_level(dpmo_value: float, shift: float = _SHIFT) -> float:
    """The Six Sigma "sigma level" for a defect rate in defects per million opportunities.

    Uses the usual 1.5-sigma long-term shift: 3.4 DPMO is 6 sigma, 66,807 DPMO
    is 3 sigma. Set ``shift=0`` for the plain normal quantile.
    """
    d = float(dpmo_value)
    if not 0 <= d <= 1_000_000:
        raise ValueError(f"DPMO must be between 0 and 1,000,000; got {dpmo_value!r}.")
    if d == 0:
        return float("inf")
    return float(stats.norm.isf(d / 1e6) + shift)


def dpmo(defects: float, units: float, opportunities: float = 1.0) -> OpsReport:
    """Defects per million opportunities (DPMO), yield and sigma level.

    Parameters
    ----------
    defects : int
        Number of defects found.
    units : int
        Number of units inspected.
    opportunities : int, default 1
        Chances for a defect on each unit (for example 5 solder joints per board).
    """
    d = positive(defects, "defects", allow_zero=True)
    u = positive(units, "units")
    o = positive(opportunities, "opportunities")
    if d > u * o:
        raise ValueError("There are more defects than opportunities (units x opportunities).")
    dpu = d / u
    value = 1e6 * d / (u * o)
    level = sigma_level(value)
    yld = 1 - d / (u * o)
    tab = pd.DataFrame(
        {
            "measure": ["DPU", "DPO", "DPMO", "yield", "sigma_level"],
            "value": [dpu, d / (u * o), value, yld, level],
        }
    )
    lines = [
        M(
            "{d} defects in {u} units with {o} opportunities each: {dpmo} defects per million opportunities.",
            "{d} cacat pada {u} unit dengan {o} peluang cacat masing-masing: {dpmo} cacat per sejuta peluang.",
            d=fmt(d, 0),
            u=fmt(u, 0),
            o=fmt(o, 0),
            dpmo=fmt(value, 0),
        ),
        M(
            "That is a yield of {y}% and a sigma level of {s} (with the usual 1.5-sigma shift).",
            "Artinya yield {y}% dan tingkat sigma {s} (dengan pergeseran 1,5 sigma yang lazim).",
            y=fmt(100 * yld, 3),
            s=fmt(level, 2),
        ),
        _sigma_advice(level),
    ]
    return ops_report(
        method=("Defects per million opportunities", "Cacat per sejuta peluang (DPMO)"),
        about=(
            "Turns a count of defects into a rate per million chances, so processes of any size can be compared.",
            "Mengubah jumlah cacat menjadi tingkat per sejuta peluang, sehingga proses berukuran apa pun bisa dibandingkan.",
        ),
        sections=[Section(("Defect rate", "Tingkat cacat"), list(lines), table=tab, digits=4)],
        values={"dpu": dpu, "dpo": d / (u * o), "dpmo": value, "yield": yld, "sigma_level": level},
        tables={"dpmo": tab},
    )


def _sigma_advice(level: float) -> Msg:
    if level >= 6:
        return M("This is world-class (Six Sigma) quality.", "Ini mutu kelas dunia (Six Sigma).")
    if level >= 4:
        return M(
            "This is good quality; a Six Sigma project would aim for 6.",
            "Mutu ini baik; proyek Six Sigma menargetkan 6.",
        )
    return M(
        "There is clear room to improve: find the main defect causes with pm.pareto(...).",
        "Masih banyak ruang perbaikan: cari penyebab cacat utama dengan pm.pareto(...).",
    )


def _within_sigma(x: np.ndarray, groups: list[np.ndarray] | None) -> tuple[float, str]:
    from .spc import _c4, _d2

    if groups is None:
        mr = np.abs(np.diff(x))
        return float(mr.mean() / _d2(2)), "MR-bar / 1.128"
    sizes = {g.size for g in groups}
    if len(sizes) == 1 and next(iter(sizes)) > 1:
        n = sizes.pop()
        if n <= 10:
            return float(np.mean([np.ptp(g) for g in groups]) / _d2(n)), "R-bar / d2"
        return float(np.mean([g.std(ddof=1) for g in groups]) / _c4(n)), "S-bar / c4"
    # Unequal sizes: pooled standard deviation (Montgomery, 2019, eq. 6.31 idea; Minitab's default).
    ss = sum(((g - g.mean()) ** 2).sum() for g in groups if g.size > 1)
    df = sum(g.size - 1 for g in groups if g.size > 1)
    if df == 0:
        raise ValueError(
            "Every subgroup has one value; leave out subgroup=... to treat them as individual values."
        )
    return float(np.sqrt(ss / df)), "pooled standard deviation"


def _ppm(mu: float, s: float, lsl: float | None, usl: float | None) -> float:
    out = 0.0
    if lsl is not None:
        out += float(stats.norm.cdf((lsl - mu) / s))
    if usl is not None:
        out += float(stats.norm.sf((usl - mu) / s))
    return 1e6 * out


def capability(
    data: Any,
    lsl: float | None = None,
    usl: float | None = None,
    target: float | None = None,
    value: str | None = None,
    subgroup: str | None = None,
    size: int | None = None,
    method: str = "normal",
    confidence: float = 0.95,
) -> OpsReport:
    """Process capability in one call: Cp, Cpk, Pp, Ppk, Cpm, PPM and sigma level.

    Parameters
    ----------
    data : list, array or DataFrame
        The measurements. A wide table (one row per subgroup) or ``subgroup``
        or ``size`` gives subgroups for the within-subgroup sigma.
    lsl, usl : float, optional
        Lower and upper specification limits. Give at least one.
    target : float, optional
        The target value, for Cpm. By default the middle of the limits.
    method : {"normal", "boxcox", "percentile"}, default "normal"
        "boxcox" transforms skewed positive data (and the limits) to normal
        first; "percentile" uses the 0.135% and 99.865% points of the data
        instead of 6 sigma (ISO 22514-2), best with 100+ values.
    confidence : float, default 0.95
        Confidence level for the intervals of Cp, Cpk and Ppk.

    Returns
    -------
    OpsReport
        ``values`` has "cp", "cpk", "pp", "ppk", "cpm", "ppm_within",
        "ppm_overall", "ppm_observed", "sigma_level", "sigma_within" and
        "sigma_overall".

    Notes
    -----
    Cp = (USL - LSL) / 6 sigma_within; Cpk = min(USL - mean, mean - LSL) /
    3 sigma_within; Pp and Ppk use the overall standard deviation;
    Cpm = (USL - LSL) / 6 sqrt(sigma_overall^2 + (mean - target)^2). The Cp
    interval uses the chi-square distribution and the Cpk interval Bissell's
    (1990) normal approximation (Montgomery, 2019, sec. 8.3.5).
    """
    from .spc import _subgroups

    if lsl is None and usl is None:
        raise ValueError("Give at least one specification limit: lsl=... and/or usl=...")
    lo = None if lsl is None else float(lsl)
    hi = None if usl is None else float(usl)
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError(f"lsl ({lo}) must be below usl ({hi}).")
    how = check_choice(method, "method", ("normal", "boxcox", "percentile"))
    conf = float(confidence)
    if not 0.5 <= conf < 1:
        raise ValueError("confidence must be between 0.5 and 1, for example 0.95.")
    has_groups = (
        subgroup is not None
        or size is not None
        or (isinstance(data, pd.DataFrame) and value is None and data.select_dtypes("number").shape[1] > 1)
        or (not isinstance(data, pd.DataFrame) and np.asarray(data, dtype=float).ndim == 2)
    )
    groups_list, _ = _subgroups(data, value, subgroup, size)
    x = np.concatenate(groups_list)
    if x.size < 5:
        raise ValueError(
            f"Capability needs at least 5 measurements; got {x.size}. 30 or more is much better."
        )
    groups = groups_list if has_groups else None

    xt, lo_t, hi_t, tgt = x, lo, hi, target
    lam = None
    if how == "boxcox":
        if (x <= 0).any():
            raise ValueError("The Box-Cox method needs all values above 0. Use method='percentile' instead.")
        xt, lam_ = stats.boxcox(x)
        lam = float(lam_)

        def bc(v: float | None) -> float | None:
            if v is None:
                return None
            if v <= 0:
                raise ValueError("Specification limits must be above 0 for the Box-Cox method.")
            return float(stats.boxcox(np.array([v]), lmbda=lam)[0])

        lo_t, hi_t, tgt = bc(lo), bc(hi), bc(target)
        if groups is not None:
            groups = [np.asarray(stats.boxcox(g, lmbda=lam)) for g in groups]

    mu = float(xt.mean())
    s_all = float(xt.std(ddof=1))
    s_w, how_w = _within_sigma(xt, groups)
    if s_all == 0 or s_w == 0:
        raise ValueError(
            "All measurements are the same, so the spread is zero and capability cannot be computed."
        )
    n = x.size
    if tgt is None and lo_t is not None and hi_t is not None:
        tgt = (lo_t + hi_t) / 2

    def idx(s: float) -> tuple[float | None, float]:
        cpu = (hi_t - mu) / (3 * s) if hi_t is not None else np.inf
        cpl = (mu - lo_t) / (3 * s) if lo_t is not None else np.inf
        cp_ = (hi_t - lo_t) / (6 * s) if hi_t is not None and lo_t is not None else None
        return cp_, float(min(cpu, cpl))

    cp, cpk = idx(s_w)
    pp, ppk = idx(s_all)
    if how == "percentile":
        q_lo, q_med, q_hi = (float(v) for v in np.quantile(x, [0.00135, 0.5, 0.99865]))
        pp = (hi - lo) / (q_hi - q_lo) if hi is not None and lo is not None else None
        ppu = (hi - q_med) / (q_hi - q_med) if hi is not None else np.inf
        ppl = (q_med - lo) / (q_med - q_lo) if lo is not None else np.inf
        ppk = float(min(ppu, ppl))
    cpm = None
    if tgt is not None and lo_t is not None and hi_t is not None:
        cpm = float((hi_t - lo_t) / (6 * np.sqrt(s_all**2 + (mu - tgt) ** 2)))

    a = 1 - conf
    z = float(stats.norm.isf(a / 2))
    ci: dict[str, tuple[float, float]] = {}
    if cp is not None:
        ci["cp"] = (
            cp * float(np.sqrt(stats.chi2.ppf(a / 2, n - 1) / (n - 1))),
            cp * float(np.sqrt(stats.chi2.ppf(1 - a / 2, n - 1) / (n - 1))),
        )
    for nm, v in (("cpk", cpk), ("ppk", ppk)):
        half = z * np.sqrt(1 / (9 * n) + v**2 / (2 * (n - 1)))
        ci[nm] = (float(v - half), float(v + half))

    ppm_w = _ppm(mu, s_w, lo_t, hi_t)
    ppm_o = _ppm(mu, s_all, lo_t, hi_t)
    n_out = int(np.sum(x < lo)) if lo is not None else 0
    n_out += int(np.sum(x > hi)) if hi is not None else 0
    obs = 1e6 * n_out / n
    level = sigma_level(min(ppm_o, 1e6)) if how != "percentile" else 3 * ppk + _SHIFT
    rows = []
    for nm, val in (("Cp", cp), ("Cpk", cpk), ("Pp", pp), ("Ppk", ppk), ("Cpm", cpm)):
        if val is None:
            continue
        lo_ci, hi_ci = ci.get(nm.lower(), (np.nan, np.nan))
        rows.append({"index": nm, "value": val, "ci_low": lo_ci, "ci_high": hi_ci, "rating": _rating(val)[0]})
    tab = pd.DataFrame(rows)
    ppm_tab = pd.DataFrame(
        {
            "source": ["observed", "expected within", "expected overall"],
            "ppm_outside": [obs, ppm_w, ppm_o],
        }
    )
    normal_check = _normality(xt, how)
    main = cpk if how != "percentile" else ppk
    lines = [
        M(
            "Mean {mu}, standard deviation within subgroups {sw} ({how}), overall {so}; {n} measurements.",
            "Rata-rata {mu}, simpangan baku dalam subgrup {sw} ({how}), keseluruhan {so}; {n} pengukuran.",
            mu=fmt(float(x.mean()), 4),
            sw=fmt(s_w, 4),
            so=fmt(s_all, 4),
            how=how_w,
            n=n,
        ),
        M(
            "Cpk = {cpk} (95% CI {l} to {u}): {rating}.",
            "Cpk = {cpk} (SK 95% {l} sampai {u}): {rating}.",
            cpk=fmt(cpk, 2),
            l=fmt(ci["cpk"][0], 2),
            u=fmt(ci["cpk"][1], 2),
            rating=M(*_rating(cpk)),
        )
        if how != "percentile"
        else M(
            "Ppk (percentile method) = {ppk}: {rating}.",
            "Ppk (metode persentil) = {ppk}: {rating}.",
            ppk=fmt(ppk, 2),
            rating=M(*_rating(ppk)),
        ),
        M(
            "Expected outside the limits: about {ppm} parts per million (observed {obs}); sigma level {lvl}.",
            "Perkiraan di luar batas: sekitar {ppm} per sejuta (teramati {obs}); tingkat sigma {lvl}.",
            ppm=fmt(ppm_o, 0),
            obs=fmt(obs, 0),
            lvl=fmt(level, 2),
        ),
    ]
    if cp is not None and cpk < 0.9 * cp:
        lines.append(
            M(
                "Cp ({cp}) is clearly above Cpk: the process is off-centre. Moving the mean towards the middle of "
                "the limits is the quickest gain.",
                "Cp ({cp}) jelas lebih besar dari Cpk: proses tidak di tengah. Menggeser rata-rata ke tengah batas "
                "adalah perbaikan tercepat.",
                cp=fmt(cp, 2),
            )
        )
    if lam is not None:
        lines.append(
            M(
                "Data and limits were Box-Cox transformed with lambda = {l} before the indices were computed.",
                "Data dan batas ditransformasi Box-Cox dengan lambda = {l} sebelum indeks dihitung.",
                l=fmt(lam, 3),
            )
        )
    sections = [
        Section(
            ("Capability", "Kapabilitas"),
            list(lines),
            table=tab,
            table_id_columns={
                "index": "indeks",
                "value": "nilai",
                "ci_low": "sk_bawah",
                "ci_high": "sk_atas",
                "rating": "penilaian",
            },
            digits=3,
        ),
        Section(
            ("Parts outside the limits", "Bagian di luar batas"),
            [],
            table=ppm_tab,
            table_id_columns={"source": "sumber", "ppm_outside": "ppm_di_luar"},
            digits=1,
        ),
    ]
    results: list[Result] = [_capable_check(main, how), *normal_check]
    values = {
        "cp": cp,
        "cpk": cpk,
        "pp": pp,
        "ppk": ppk,
        "cpm": cpm,
        "ci": ci,
        "ppm_within": ppm_w,
        "ppm_overall": ppm_o,
        "ppm_observed": obs,
        "sigma_level": level,
        "sigma_within": s_w,
        "sigma_overall": s_all,
        "mean": float(x.mean()),
        "n": n,
        "boxcox_lambda": lam,
    }

    def plot(ax: Any, language: str) -> None:
        ax.hist(x, bins="auto", density=True, color="#9fc5e8", edgecolor="white")
        grid = np.linspace(x.min(), x.max(), 200)
        if how == "normal":
            ax.plot(grid, stats.norm.pdf(grid, mu, s_all), color="#1f4e79")
        for v, lab in ((lo, "LSL"), (hi, "USL")):
            if v is not None:
                ax.axvline(v, color="#dc2626", linestyle="--")
                ax.text(v, ax.get_ylim()[1] * 0.95, lab, color="#dc2626", ha="center")
        ax.set_title("Kapabilitas proses" if language == "id" else "Process capability")

    return ops_report(
        method=("Process capability analysis", "Analisis kapabilitas proses"),
        about=(
            "Compares the natural spread of the process with the specification limits, to tell whether it makes "
            "parts inside the limits.",
            "Membandingkan sebaran alami proses dengan batas spesifikasi, untuk menilai apakah proses menghasilkan "
            "produk di dalam batas.",
        ),
        sections=sections,
        values=values,
        tables={"indices": tab, "ppm": ppm_tab},
        results=results,
        plotter=plot,
    )


def _rating(v: float) -> tuple[str, str]:
    if v >= 2:
        return "Six Sigma level (2 or more)", "setara Six Sigma (2 atau lebih)"
    if v >= 1.67:
        return "excellent (1.67 or more)", "sangat baik (1,67 atau lebih)"
    if v >= 1.33:
        return "capable (1.33 or more)", "mampu (1,33 atau lebih)"
    if v >= 1:
        return "barely capable (1 to 1.33)", "hampir mampu (1 sampai 1,33)"
    return "not capable (below 1)", "tidak mampu (di bawah 1)"


def _capable_check(v: float, how: str) -> Result:
    name_ = "Ppk" if how == "percentile" else "Cpk"
    ok = v >= 1.33
    unclear = 1 <= v < 1.33
    return ops_check(
        key="capability",
        name=M("Is the process capable?", "Apakah proses mampu?"),
        checks=M(
            "Whether the process spread fits inside the specification with room to spare ({k} of 1.33 or more).",
            "Apakah sebaran proses muat di dalam spesifikasi dengan ruang cukup ({k} 1,33 atau lebih).",
            k=name_,
        ),
        verdict=M(
            "{yes} {k} is {v}.",
            "{yes} {k} = {v}.",
            yes=M("Yes.", "Ya.") if ok else (M("Only just.", "Hampir.") if unclear else M("No.", "Tidak.")),
            k=name_,
            v=fmt(v, 2),
        ),
        meaning=M(
            "Almost every part is inside the limits, with a safety margin.",
            "Hampir semua produk berada di dalam batas, dengan margin aman.",
        )
        if ok
        else M(
            "Some parts will fall outside the limits, or will once the process drifts a little.",
            "Sebagian produk akan keluar batas, atau akan keluar bila proses sedikit bergeser.",
        ),
        next_step=M(
            "Keep watching the process with a control chart so it stays this good.",
            "Terus pantau proses dengan peta kendali agar tetap sebaik ini.",
        )
        if ok
        else M(
            "Make sure the process is stable first (pm.control_chart). Then centre it on the target and cut its spread "
            "(find the biggest sources of variation, for example with a DOE or pm.gage_rr for the measuring system).",
            "Pastikan dulu proses stabil (pm.control_chart). Lalu pusatkan pada target dan kurangi sebarannya (cari sumber "
            "variasi terbesar, misalnya dengan DOE atau pm.gage_rr untuk sistem pengukuran).",
        ),
        statistic=v,
        problem=None if unclear else not ok,
        statistic_name=name_,
        outcome="capable" if ok else ("marginal" if unclear else "not_capable"),
    )


def _normality(x: np.ndarray, how: str) -> list[Result]:
    if how == "percentile" or x.size < 8:
        return []
    w, p = stats.shapiro(x[:5000])
    ok = p >= 0.05
    return [
        ops_check(
            key="capability_normality",
            name=M("Are the data close to normal?", "Apakah data mendekati normal?"),
            checks=M(
                "Shapiro-Wilk test. Normal-based capability numbers are only right for roughly normal data.",
                "Uji Shapiro-Wilk. Angka kapabilitas berbasis normal hanya tepat untuk data yang kira-kira normal.",
            ),
            verdict=M("Yes, no clear departure from normal.", "Ya, tidak ada penyimpangan jelas dari normal.")
            if ok
            else M("No, the data are clearly not normal.", "Tidak, data jelas tidak normal."),
            meaning=M("The PPM and sigma level can be trusted.", "PPM dan tingkat sigma dapat dipercaya.")
            if ok
            else M(
                "The PPM, sigma level and indices may be wrong, mostly in the tails.",
                "PPM, tingkat sigma dan indeks bisa keliru, terutama di ekor sebaran.",
            ),
            next_step=M("No change needed.", "Tidak perlu perubahan.")
            if ok
            else M(
                "Rerun with method='boxcox' (positive skewed data) or method='percentile' (100+ values).",
                "Jalankan ulang dengan method='boxcox' (data positif yang menceng) atau method='percentile' (100+ nilai).",
            ),
            statistic=float(w),
            p_value=float(p),
            alpha=0.05,
            problem=not ok,
            statistic_name="W",
            outcome="normal" if ok else "not_normal",
        )
    ]
