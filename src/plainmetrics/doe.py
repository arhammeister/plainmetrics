"""Design of experiments: factorial, fractional, Plackett-Burman and response surface designs (added in 0.5.0).

Plan the runs first, then analyse them:

- :func:`factorial_design` - 2-level full or fractional factorial designs (with
  generators such as ``{"D": "ABC"}``), replicates, centre points, randomised run order,
  defining relation, resolution and aliases.
- :func:`plackett_burman` - screening designs for many factors in few runs.
- :func:`central_composite` and :func:`box_behnken` - response surface designs.
- :func:`analyze_factorial` - effects, ANOVA (or Lenth's method when there are no
  error degrees of freedom), and a half-normal plot.
- :func:`response_surface` - second-order model, stationary point and canonical analysis.

References: Montgomery, *Design and Analysis of Experiments* (10th ed., 2019),
ch. 6-11; Box, Hunter & Hunter, *Statistics for Experimenters* (2nd ed., 2005);
Plackett & Burman (1946); Lenth (1989). Effects and coefficients equal R's
``lm`` on the coded design (checked in the tests).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, ops_report

__all__ = [
    "factorial_design",
    "plackett_burman",
    "central_composite",
    "box_behnken",
    "analyze_factorial",
    "response_surface",
]

_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O are skipped, as in the textbooks
_PB12 = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]  # Plackett & Burman (1946), N = 12


def _factor_spec(
    factors: int | Sequence[str] | Mapping[str, tuple[float, float]],
) -> tuple[list[str], dict[str, tuple[float, float]]]:
    if isinstance(factors, (int, np.integer)) and not isinstance(factors, bool):
        k = int(factors)
        if not 2 <= k <= len(_LETTERS):
            raise ValueError(f"Number of factors must be from 2 to {len(_LETTERS)}.")
        names = list(_LETTERS[:k])
        return names, dict.fromkeys(names, (-1.0, 1.0))
    if isinstance(factors, Mapping):
        names = [str(k) for k in factors]
        rng: dict[str, tuple[float, float]] = {}
        for key, v in factors.items():
            lo, hi = (float(x) for x in v)
            if lo == hi:
                raise ValueError(f"Factor {key!r} needs two different levels.")
            rng[str(key)] = (lo, hi)
        if len(names) < 2:
            raise ValueError("A design needs at least 2 factors.")
        return names, rng
    if isinstance(factors, bool):
        raise TypeError("factors must be a number, a list of names or a dict of (low, high) levels.")
    names = [str(f) for f in factors]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Give at least 2 factor names, all different.")
    return names, dict.fromkeys(names, (-1.0, 1.0))


def _actual(coded: pd.DataFrame, ranges: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    out = coded.copy()
    for f, (lo, hi) in ranges.items():
        out[f] = (lo + hi) / 2 + coded[f] * (hi - lo) / 2
    return out


def _finish(
    coded: pd.DataFrame,
    ranges: Mapping[str, tuple[float, float]],
    replicates: int,
    center_points: int,
    randomize: bool,
    seed: int | None,
) -> pd.DataFrame:
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, (int, np.integer))
        or not 1 <= replicates <= 100
    ):
        raise ValueError("replicates must be a whole number from 1 to 100.")
    if (
        isinstance(center_points, bool)
        or not isinstance(center_points, (int, np.integer))
        or not 0 <= center_points <= 100
    ):
        raise ValueError("center_points must be a whole number from 0 to 100.")
    base = pd.concat([coded] * int(replicates), ignore_index=True)
    if center_points:
        base = pd.concat(
            [base, pd.DataFrame(0.0, index=range(int(center_points)), columns=coded.columns)],
            ignore_index=True,
        )
    base.insert(0, "std_order", np.arange(1, len(base) + 1))
    order = np.random.default_rng(seed).permutation(len(base)) if randomize else np.arange(len(base))
    run = base.iloc[order].reset_index(drop=True)
    run.insert(0, "run_order", np.arange(1, len(run) + 1))
    actual = _actual(run[list(coded.columns)], ranges)
    for f in coded.columns:
        run[f"{f}_coded"] = run[f]
        run[f] = actual[f]
    return run


def _word_product(words: Sequence[str]) -> str:
    out: set[str] = set()
    for w in words:
        out ^= set(w)
    return "".join(sorted(out, key=_LETTERS.index))


def factorial_design(
    factors: int | Sequence[str] | Mapping[str, tuple[float, float]],
    generators: Mapping[str, str] | None = None,
    replicates: int = 1,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 12345,
) -> OpsReport:
    """A 2-level full or fractional factorial design.

    Parameters
    ----------
    factors : int, list of names, or dict
        Number of factors, their names, or ``{name: (low, high)}`` in real units.
    generators : dict, optional
        For a fractional design, extra factors defined from the base factors by
        letter, for example ``{"D": "ABC"}`` for a 2^(4-1) design (factor D is run at
        the level of the product of A, B and C). Letters refer to the factors in order
        (A, B, C, ...).
    replicates : int, default 1
    center_points : int, default 0
        Runs at the middle of every factor, to check for curvature.
    randomize : bool, default True
        Shuffle the run order (always run experiments in random order).
    seed : int or None, default 12345

    Returns
    -------
    OpsReport
        ``tables["design"]`` has run order, standard order, actual and coded
        levels; ``values`` has "runs", "resolution", "defining_relation" and
        "aliases" (for fractional designs).
    """
    names, ranges = _factor_spec(factors)
    k = len(names)
    letters = _LETTERS[:k]
    gens = {str(g).upper(): str(w).upper() for g, w in (generators or {}).items()}
    for g, w in gens.items():
        if g not in letters or not set(w) <= set(letters) or g in w:
            raise ValueError(f"Generator {g}={w} is not valid for {k} factors ({letters}).")
    base = [c for c in letters if c not in gens]
    if any(set(w) - set(base) for w in gens.values()):
        raise ValueError("Generators must use only base factors (those without a generator).")
    if len(base) > 15:
        raise ValueError("At most 15 base factors (32,768 runs).")
    grid = np.array(list(itertools.product([-1.0, 1.0], repeat=len(base))))[:, ::-1]
    coded = pd.DataFrame(grid, columns=base)
    for g, w in gens.items():
        coded[g] = coded[list(w)].prod(axis=1)
    coded = coded[list(letters)]
    coded.columns = names
    words = ["".join(sorted(set(w) | {g}, key=_LETTERS.index)) for g, w in gens.items()]
    relation = sorted(
        {_word_product(c) for r in range(1, len(words) + 1) for c in itertools.combinations(words, r)},
        key=lambda s: (len(s), s),
    )
    resolution = min((len(w) for w in relation), default=None)
    aliases: dict[str, list[str]] = {}
    if relation:
        effects = list(letters) + ["".join(p) for p in itertools.combinations(letters, 2)]
        for e in effects:
            al = sorted({_word_product([e, w]) for w in relation}, key=lambda s: (len(s), s))
            aliases[e] = [a for a in al if len(a) <= 3]
    design = _finish(coded, ranges, replicates, center_points, randomize, seed)
    roman = {3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}
    lines = [
        M(
            "{kind} design for {k} factors in {n} runs ({rep} replicate(s), {c} centre point(s)).",
            "Desain {kind} untuk {k} faktor dalam {n} run ({rep} replikasi, {c} titik pusat).",
            kind=M("2^{k} full factorial", "faktorial penuh 2^{k}", k=k)
            if not gens
            else M("2^({k}-{p}) fractional factorial", "faktorial fraksional 2^({k}-{p})", k=k, p=len(gens)),
            k=k,
            n=len(design),
            rep=replicates,
            c=center_points,
        )
    ]
    if gens:
        letter_map = dict(zip(letters, names, strict=True))
        lines.append(
            M(
                "Defining relation I = {rel}; resolution {res}. {what}",
                "Relasi pendefinisi I = {rel}; resolusi {res}. {what}",
                rel=" = ".join(relation),
                res=roman.get(resolution or 0, str(resolution)),
                what=M(
                    "Main effects are mixed up with two-factor interactions: use it only for screening.",
                    "Efek utama tercampur dengan interaksi dua faktor: gunakan hanya untuk penyaringan.",
                )
                if resolution == 3
                else (
                    M(
                        "Main effects are clear of two-factor interactions, but those interactions are mixed up with each other.",
                        "Efek utama bebas dari interaksi dua faktor, tetapi interaksi itu tercampur satu sama lain.",
                    )
                    if resolution == 4
                    else M(
                        "Main effects and two-factor interactions can all be estimated.",
                        "Efek utama dan interaksi dua faktor dapat diestimasi semua.",
                    )
                ),
            )
        )
        if letter_map != {c: c for c in letters}:
            lines.append(
                M("Letters: {m}.", "Huruf: {m}.", m=", ".join(f"{a} = {b}" for a, b in letter_map.items()))
            )
    lines.append(
        M(
            "Run the experiments in the run_order column, record the response, then analyse with pm.analyze_factorial(...).",
            "Jalankan percobaan sesuai kolom run_order, catat respons, lalu analisis dengan pm.analyze_factorial(...).",
        )
    )
    alias_tab = pd.DataFrame(
        [{"effect": e, "aliases": " = ".join(a)} for e, a in aliases.items()], columns=["effect", "aliases"]
    )
    return ops_report(
        method=("Factorial design", "Desain faktorial"),
        about=(
            "Plans which combinations of factor settings to run so that every factor's effect can be measured.",
            "Merencanakan kombinasi setelan faktor yang dijalankan agar efek setiap faktor dapat diukur.",
        ),
        sections=[Section(("Design", "Desain"), list(lines), table=design, digits=4)],
        values={
            "runs": len(design),
            "resolution": resolution,
            "defining_relation": relation,
            "aliases": aliases,
            "factors": names,
        },
        tables={"design": design, "aliases": alias_tab},
    )


def _hadamard_pb(runs: int) -> np.ndarray:
    if runs == 12:
        rows = [np.roll(_PB12, i) for i in range(11)]
        return np.vstack([np.array(rows), -np.ones(11)])
    if runs in (4, 8, 16, 32, 64):
        from scipy.linalg import hadamard

        H = np.asarray(hadamard(runs), dtype=float)
        return np.asarray(H[:, 1:])
    raise ValueError("Plackett-Burman designs here have 4, 8, 12, 16, 32 or 64 runs.")


def plackett_burman(
    factors: int | Sequence[str] | Mapping[str, tuple[float, float]],
    runs: int | None = None,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 12345,
) -> OpsReport:
    """Plackett-Burman screening design: up to N - 1 factors in N runs.

    The 12-run design uses Plackett & Burman's (1946) generator row; 4, 8, 16, 32
    and 64 runs use Sylvester Hadamard matrices (equal to the saturated 2^(k-p)
    resolution III designs). Only main effects can be estimated; each is partly
    mixed with two-factor interactions.
    """
    names, ranges = _factor_spec(factors)
    k = len(names)
    if runs is None:
        runs = next(n for n in (4, 8, 12, 16, 32, 64) if n - 1 >= k) if k <= 63 else None
    if runs is None or runs - 1 < k:
        raise ValueError(f"{runs} runs cannot hold {k} factors (at most runs - 1).")
    H = _hadamard_pb(int(runs))[:, :k]
    coded = pd.DataFrame(H, columns=names)
    design = _finish(coded, ranges, 1, center_points, randomize, seed)
    lines = [
        M(
            "Screening design: {k} factors in {n} runs. Use it to find the few factors that matter, then study those with a factorial design.",
            "Desain penyaringan: {k} faktor dalam {n} run. Gunakan untuk menemukan sedikit faktor yang berpengaruh, lalu pelajari dengan desain faktorial.",
            k=k,
            n=len(design),
        )
    ]
    return ops_report(
        method=("Plackett-Burman design", "Desain Plackett-Burman"),
        about=(
            "Tests many factors in very few runs, to screen out the ones that do not matter.",
            "Menguji banyak faktor dalam sedikit run, untuk menyaring faktor yang tidak berpengaruh.",
        ),
        sections=[Section(("Design", "Desain"), list(lines), table=design, digits=4)],
        values={"runs": len(design), "factors": names},
        tables={"design": design},
    )


def central_composite(
    factors: int | Sequence[str] | Mapping[str, tuple[float, float]],
    alpha: str | float = "rotatable",
    center_points: int = 5,
    randomize: bool = True,
    seed: int | None = 12345,
) -> OpsReport:
    """Central composite design (CCD) for a second-order response surface.

    ``alpha`` is the axial distance: "rotatable" (2^(k/4)), "face" (1, face-centred)
    or a number. Real-unit ranges give the factorial (+/-1) levels; axial points
    go beyond them unless alpha = "face" (Montgomery, 2019, sec. 11.4).
    """
    names, ranges = _factor_spec(factors)
    k = len(names)
    if isinstance(alpha, str):
        a = {"rotatable": 2 ** (k / 4), "face": 1.0}.get(
            check_choice(alpha, "alpha", ("rotatable", "face")), 1.0
        )
    else:
        a = float(alpha)
        if a <= 0:
            raise ValueError("alpha must be positive.")
    fact = np.array(list(itertools.product([-1.0, 1.0], repeat=k)))[:, ::-1]
    axial = np.vstack([v * a * np.eye(k)[i] for i in range(k) for v in (-1, 1)])
    coded = pd.DataFrame(np.vstack([fact, axial]), columns=names)
    design = _finish(coded, ranges, 1, center_points, randomize, seed)
    design["point_type"] = np.where(
        (design[[f"{f}_coded" for f in names]].abs() == 0).all(axis=1),
        "centre",
        np.where(
            (design[[f"{f}_coded" for f in names]].abs().round(9) == 1).all(axis=1), "factorial", "axial"
        ),
    )
    lines = [
        M(
            "Central composite design: {k} factors, {n} runs, axial distance {a}.",
            "Desain komposit pusat: {k} faktor, {n} run, jarak aksial {a}.",
            k=k,
            n=len(design),
            a=fmt(a, 4),
        )
    ]
    return ops_report(
        method=("Central composite design", "Desain komposit pusat"),
        about=(
            "Runs for fitting a curved (second-order) model to find the best settings.",
            "Run untuk menyesuaikan model lengkung (orde dua) guna mencari setelan terbaik.",
        ),
        sections=[Section(("Design", "Desain"), list(lines), table=design, digits=4)],
        values={"runs": len(design), "alpha": a, "factors": names},
        tables={"design": design},
    )


def box_behnken(
    factors: int | Sequence[str] | Mapping[str, tuple[float, float]],
    center_points: int = 3,
    randomize: bool = True,
    seed: int | None = 12345,
) -> OpsReport:
    """Box-Behnken design (3 to 7 factors): every pair of factors at +/-1 with the rest at the centre.

    No run sits at a corner of the region, which helps when extreme combinations are
    unsafe or impossible (Box & Behnken, 1960). For 3 to 5 factors this is the
    standard design; for more it is the pairwise construction.
    """
    names, ranges = _factor_spec(factors)
    k = len(names)
    if not 3 <= k <= 7:
        raise ValueError("Box-Behnken designs here are for 3 to 7 factors.")
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        for a, b in itertools.product([-1.0, 1.0], repeat=2):
            r = np.zeros(k)
            r[i], r[j] = a, b
            rows.append(r)
    coded = pd.DataFrame(np.array(rows), columns=names)
    design = _finish(coded, ranges, 1, center_points, randomize, seed)
    lines = [
        M(
            "Box-Behnken design: {k} factors, {n} runs.",
            "Desain Box-Behnken: {k} faktor, {n} run.",
            k=k,
            n=len(design),
        )
    ]
    return ops_report(
        method=("Box-Behnken design", "Desain Box-Behnken"),
        about=(
            "Runs for a second-order model that avoid extreme corner settings.",
            "Run untuk model orde dua yang menghindari setelan sudut ekstrem.",
        ),
        sections=[Section(("Design", "Desain"), list(lines), table=design, digits=4)],
        values={"runs": len(design), "factors": names},
        tables={"design": design},
    )


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------


def _coded_frame(
    data: pd.DataFrame, response: str, factors: Sequence[str]
) -> tuple[np.ndarray, pd.DataFrame]:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a DataFrame with one row per run.")
    for c in [response, *factors]:
        if c not in data.columns:
            raise KeyError(f"No column called {c!r}. The columns are: {', '.join(map(str, data.columns))}.")
    if len(factors) < 1:
        raise ValueError("Give at least one factor.")
    y = pd.to_numeric(data[response], errors="coerce").to_numpy(dtype=float)
    if np.isnan(y).any():
        raise ValueError(f"{response!r} has missing or non-numeric values.")
    X = pd.DataFrame(index=data.index)
    for f in factors:
        v = pd.to_numeric(data[f], errors="coerce")
        if v.isna().any():
            raise ValueError(f"Factor {f!r} must be numeric levels (for example -1/1 or real settings).")
        lo, hi = float(v.min()), float(v.max())
        if lo == hi:
            raise ValueError(f"Factor {f!r} has only one level.")
        X[f] = (v - (lo + hi) / 2) / ((hi - lo) / 2)
    return y, X.reset_index(drop=True)


def _lenth(effects: np.ndarray) -> tuple[float, float, float]:
    """Lenth's (1989) pseudo standard error, margin of error and simultaneous margin."""
    a = np.abs(effects)
    s0 = 1.5 * np.median(a)
    pse = 1.5 * np.median(a[a < 2.5 * s0]) if (a < 2.5 * s0).any() else s0
    m = effects.size
    d = m / 3
    me = float(stats.t.ppf(0.975, d)) * pse
    gamma = (1 + 0.95 ** (1 / m)) / 2
    sme = float(stats.t.ppf(gamma, d)) * pse
    return float(pse), me, sme


def analyze_factorial(
    data: pd.DataFrame, response: str, factors: Sequence[str], max_order: int = 2, alpha: float = 0.05
) -> OpsReport:
    """Analyse a 2-level factorial (or screening) experiment: effects, ANOVA and a half-normal plot.

    Parameters
    ----------
    data : DataFrame
        One row per run, with the factor levels (coded -1/+1 or real low/high; centre
        points allowed) and the response.
    response : str
    factors : list of str
    max_order : int, default 2
        Highest interaction included (2 = two-factor interactions). Terms that the
        design cannot estimate (aliased) are dropped.

    Notes
    -----
    Effect = 2 x the coefficient on the coded (-1/+1) scale (Montgomery, 2019,
    sec. 6.3). With error degrees of freedom, effects get t-tests; without them
    (an unreplicated design), Lenth's (1989) pseudo standard error is used.
    """
    y, X = _coded_frame(data, response, factors)
    order = int(max_order)
    if not 1 <= order <= len(factors):
        raise ValueError(f"max_order must be from 1 to {len(factors)}.")
    cols: dict[str, np.ndarray] = {}
    for r in range(1, order + 1):
        for combo in itertools.combinations(factors, r):
            cols[":".join(combo)] = X[list(combo)].prod(axis=1).to_numpy()
    names = ["(Intercept)"]
    mats = [np.ones(len(y))]
    for nm, v in cols.items():
        trial = np.column_stack([*mats, v])
        if np.linalg.matrix_rank(trial) > len(mats):
            names.append(nm)
            mats.append(v)
    D = np.column_stack(mats)
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    df_e = len(y) - D.shape[1]
    effects = 2 * coef[1:]
    tab = pd.DataFrame({"term": names[1:], "effect": effects, "coefficient": coef[1:]})
    a = float(alpha)
    method = "lenth"
    if df_e > 0:
        mse = float(resid @ resid / df_e)
        cov = mse * np.linalg.inv(D.T @ D)
        se = np.sqrt(np.diag(cov))[1:]
        tab["t"] = coef[1:] / se
        tab["p_value"] = 2 * stats.t.sf(np.abs(tab["t"]), df_e)
        tab["significant"] = tab["p_value"] < a
        method = "anova"
        values_extra: dict[str, Any] = {"mse": mse, "df_error": df_e}
    else:
        pse, me, sme = _lenth(effects)
        tab["significant"] = np.abs(effects) > me
        values_extra = {"pse": pse, "margin_of_error": me, "simultaneous_margin": sme}
    tab = tab.reindex(tab["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    sig = tab.loc[tab["significant"], "term"].tolist()
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    lines = [
        M(
            "Largest effect: {t} ({e}): changing it from low to high moves the response by {e} on average.",
            "Efek terbesar: {t} ({e}): mengubahnya dari rendah ke tinggi menggeser respons rata-rata sebesar {e}.",
            t=str(tab["term"].iloc[0]),
            e=fmt(float(tab["effect"].iloc[0]), 4),
        ),
        M(
            "Effects that matter ({how}): {s}.",
            "Efek yang berpengaruh ({how}): {s}.",
            how=M("t-tests, alpha = {a}", "uji t, alpha = {a}", a=fmt(a, 2))
            if method == "anova"
            else M("Lenth's method, no error degrees of freedom", "metode Lenth, tanpa derajat bebas galat"),
            s=", ".join(sig) or "-",
        ),
        M(
            "Set the important factors to the level that moves the response the way you want; factors that do not matter can be set for cost or convenience.",
            "Atur faktor penting ke level yang menggerakkan respons sesuai keinginan; faktor yang tidak berpengaruh bisa diatur berdasarkan biaya atau kemudahan.",
        ),
    ]
    center = (X.abs().sum(axis=1) == 0).to_numpy()
    curvature = None
    if center.any() and (~center).sum() > 0 and center.sum() >= 1:
        curvature = float(y[~center].mean() - y[center].mean())
        lines.append(
            M(
                "Centre points differ from the corner average by {c}: {txt}",
                "Titik pusat berbeda dari rata-rata sudut sebesar {c}: {txt}",
                c=fmt(curvature, 4),
                txt=M(
                    "check for curvature before trusting a straight-line model.",
                    "periksa kelengkungan sebelum memercayai model garis lurus.",
                )
                if method == "anova"
                and df_e > 0
                and abs(curvature)
                > 2 * np.sqrt(values_extra["mse"] * (1 / center.sum() + 1 / (~center).sum()))
                else M("no clear curvature.", "tidak ada kelengkungan yang jelas."),
            )
        )

    def plot(ax: Any, language: str) -> None:
        e = np.sort(np.abs(effects))
        q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, e.size + 1) - 0.5) / e.size)
        ax.plot(q, e, "o", color="#1f4e79")
        lab = tab.set_index(tab["effect"].abs())["term"]
        for qq, ee in zip(q[-3:], e[-3:], strict=True):
            ax.annotate(str(lab.get(ee, "")), (qq, ee))
        ax.set_xlabel("Kuantil half-normal" if language == "id" else "Half-normal quantile")
        ax.set_ylabel("|efek|" if language == "id" else "|effect|")
        ax.set_title("Plot half-normal efek" if language == "id" else "Half-normal plot of effects")

    return ops_report(
        method=("Factorial experiment analysis", "Analisis percobaan faktorial"),
        about=(
            "Measures how much each factor, and each pair of factors together, changes the response.",
            "Mengukur seberapa besar setiap faktor, dan setiap pasangan faktor, mengubah respons.",
        ),
        sections=[
            Section(
                ("Effects", "Efek"),
                list(lines),
                table=tab,
                table_id_columns={
                    "term": "suku",
                    "effect": "efek",
                    "coefficient": "koefisien",
                    "significant": "berpengaruh",
                },
                digits=4,
            )
        ],
        values={
            "effects": dict(zip(tab["term"], tab["effect"], strict=True)),
            "significant": sig,
            "r_squared": r2,
            "intercept": float(coef[0]),
            "method": method,
            "curvature": curvature,
            **values_extra,
        },
        tables={"effects": tab},
        plotter=plot,
    )


def response_surface(
    data: pd.DataFrame, response: str, factors: Sequence[str], goal: str = "max"
) -> OpsReport:
    """Fit a second-order response surface and find its stationary point.

    The model y = b0 + sum b_i x_i + sum b_ii x_i^2 + sum b_ij x_i x_j is fitted on
    coded factors (the smallest and largest level of each factor become -1 and +1;
    in a rotatable CCD these are the axial points). The stationary point
    x_s = -B^(-1) b / 2 is reported in coded and real units, and the eigenvalues of
    B tell whether it is a maximum, minimum or saddle (Montgomery, 2019, sec. 11.3).
    """
    y, X = _coded_frame(data, response, factors)
    k = len(factors)
    terms = (
        list(factors)
        + [f"{f}^2" for f in factors]
        + [f"{a}:{b}" for a, b in itertools.combinations(factors, 2)]
    )
    D = np.column_stack(
        [np.ones(len(y))]
        + [X[f].to_numpy() for f in factors]
        + [X[f].to_numpy() ** 2 for f in factors]
        + [(X[a] * X[b]).to_numpy() for a, b in itertools.combinations(factors, 2)]
    )
    if np.linalg.matrix_rank(D) < D.shape[1]:
        raise ValueError(
            "The design cannot fit a second-order model; use a central composite or Box-Behnken design."
        )
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    b = coef[1 : k + 1]
    B = np.diag(coef[k + 1 : 2 * k + 1])
    for idx, (i, j) in enumerate(itertools.combinations(range(k), 2)):
        B[i, j] = B[j, i] = coef[2 * k + 1 + idx] / 2
    xs = -0.5 * np.linalg.solve(B, b)
    ys = float(coef[0] + 0.5 * xs @ b)
    eig = np.linalg.eigvalsh(B)
    kind = "maximum" if np.all(eig < 0) else ("minimum" if np.all(eig > 0) else "saddle point")
    resid = y - D @ coef
    df_e = len(y) - D.shape[1]
    r2 = 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    lo_hi = {f: (float(pd.to_numeric(data[f]).min()), float(pd.to_numeric(data[f]).max())) for f in factors}
    xs_actual = {f: (lo + hi) / 2 + xs[i] * (hi - lo) / 2 for i, (f, (lo, hi)) in enumerate(lo_hi.items())}
    tab = pd.DataFrame({"term": ["(Intercept)", *terms], "coefficient": coef})
    goal_ = check_choice(goal, "goal", ("max", "min"))
    inside = bool(np.all(np.abs(xs) <= 1.5))
    lines = [
        M(
            "Stationary point ({kind}) at {pt}; predicted response {y}.",
            "Titik stasioner ({kind}) pada {pt}; respons terprediksi {y}.",
            kind=M(
                {"maximum": "a maximum", "minimum": "a minimum", "saddle point": "a saddle point"}[kind],
                {"maximum": "maksimum", "minimum": "minimum", "saddle point": "titik pelana"}[kind],
            ),
            pt=", ".join(f"{f} = {fmt(v, 4)}" for f, v in xs_actual.items()),
            y=fmt(ys, 4),
        ),
        M(
            "Model R-squared {r2} with {df} residual degrees of freedom.",
            "R-kuadrat model {r2} dengan {df} derajat bebas residual.",
            r2=fmt(r2, 4),
            df=df_e,
        ),
    ]
    wanted = (goal_ == "max" and kind == "maximum") or (goal_ == "min" and kind == "minimum")
    lines.append(
        M(
            "This is the best setting; confirm it with a few extra runs there.",
            "Ini setelan terbaik; pastikan dengan beberapa run tambahan di titik itu.",
        )
        if wanted and inside
        else M(
            "This point is not the {g} you want inside the studied region: move the experiment in the direction of improvement (steepest ascent) and run a new design.",
            "Titik ini bukan {g} yang diinginkan di dalam daerah yang dipelajari: geser percobaan ke arah perbaikan (steepest ascent) dan jalankan desain baru.",
            g=M("maximum", "maksimum") if goal_ == "max" else M("minimum", "minimum"),
        )
    )
    return ops_report(
        method=("Response surface analysis", "Analisis permukaan respons"),
        about=(
            "Fits a curved model to find the factor settings that give the best response.",
            "Menyesuaikan model lengkung untuk mencari setelan faktor yang memberi respons terbaik.",
        ),
        sections=[
            Section(
                ("Response surface", "Permukaan respons"),
                list(lines),
                table=tab,
                table_id_columns={"term": "suku", "coefficient": "koefisien"},
                digits=5,
            )
        ],
        values={
            "stationary_point": xs_actual,
            "stationary_point_coded": dict(zip(factors, xs.tolist(), strict=True)),
            "predicted": ys,
            "eigenvalues": eig.tolist(),
            "kind": kind,
            "r_squared": r2,
            "coefficients": dict(zip(tab["term"], tab["coefficient"], strict=True)),
        },
        tables={"coefficients": tab},
    )
