"""Systems of equations and first-difference panels (added in 0.4.0).

:func:`plainmetrics.explain` uses this module for:

- seemingly unrelated regressions (``linearmodels.system.SUR``),
- three-stage least squares (``linearmodels.system.IV3SLS``),
- first-difference panel regressions (``linearmodels.panel.FirstDifferenceOLS``).

Checks that can be run on their own: :func:`equation_independence`
(Breusch-Pagan LM test of whether the equations' errors are related) and
:func:`fd_serial_correlation` (Wooldridge's test for first-difference
panels).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from ._advice_core import Msg
from ._compat import check_alpha
from ._ext import ci_msg, coef, make_result, note, num, num_id, pp, register_test, report, run
from ._model_report import ModelReport
from ._result import Result
from .guides import guide_for

M = Msg

register_test(
    "equation_independence",
    "Breusch-Pagan LM test (are the equations' errors related?)",
    "Uji LM Breusch-Pagan (apakah galat antar persamaan terkait?)",
    "the errors of the different equations are unrelated, so estimating them one by one loses nothing",
    "galat dari persamaan-persamaan yang berbeda tidak terkait, jadi mengestimasinya satu per satu tidak "
    "kehilangan apa pun",
)
register_test(
    "fd_serial",
    "Wooldridge test for first-difference panels (serial correlation)",
    "Uji Wooldridge untuk panel first-difference (korelasi serial)",
    "the changes in the errors are unrelated from one period to the next, as first differencing assumes",
    "perubahan galat tidak terkait dari satu periode ke periode berikutnya, sesuai anggapan first differencing",
)


def kind_of(model) -> str | None:
    """The kind of model this module reads, or None."""
    inner = type(getattr(model, "model", None)).__name__
    if type(model).__name__ == "SystemResults" or inner in ("SUR", "IV3SLS"):
        if inner == "SUR":
            return "sur"
        if inner == "IV3SLS":
            return "3sls"
    if inner == "FirstDifferenceOLS":
        return "panel_fd"
    return None


def _equation_residuals(model) -> tuple[list[str], np.ndarray]:
    """Residuals of each equation estimated on its own (OLS for SUR, 2SLS for 3SLS)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = model.model.fit(method="ols", cov_type="unadjusted")
    resid = np.asarray(single.resids, dtype=float)
    return [str(c) for c in single.resids.columns], resid


def equation_independence(model, alpha: float = 0.05) -> Result:
    """Breusch and Pagan (1980) LM test: are the errors of a system's equations related?

    LM = T * (sum of squared correlations between the equations' errors,
    each pair once), chi-squared with M(M-1)/2 degrees of freedom. The errors
    come from estimating each equation on its own (OLS, or 2SLS for 3SLS).
    SUR and 3SLS only gain over one-by-one estimation when this finds a link.

    Parameters
    ----------
    model : fitted ``linearmodels`` SUR or IV3SLS results
    alpha : float, default 0.05
    """
    alpha = check_alpha(alpha)
    if kind_of(model) not in ("sur", "3sls"):
        raise TypeError(
            "equation_independence() needs a fitted SUR or IV3SLS model from linearmodels.system."
        )
    names, resid = _equation_residuals(model)
    m = resid.shape[1]
    if m < 2:
        raise ValueError("the system has only one equation.")
    t = resid.shape[0]
    corr = np.corrcoef(resid, rowvar=False)
    lm = float(t * np.sum(np.triu(corr, 1) ** 2))
    df = m * (m - 1) // 2
    p = float(stats.chi2.sf(lm, df))
    problem = p >= alpha  # "problem" here: no link, so the system estimator buys nothing
    pairs = {f"{names[i]}-{names[j]}": float(corr[i, j]) for i in range(m) for j in range(i + 1, m)}
    strongest = max(pairs.items(), key=lambda kv: abs(kv[1]))
    checks = M(
        "Whether the errors of the {m} equations are related. Estimating the equations together (SUR or 3SLS) "
        "only gains precision when they are.",
        "Apakah galat dari {m} persamaan saling terkait. Mengestimasi persamaan bersama-sama (SUR atau 3SLS) hanya "
        "menambah presisi bila memang terkait.",
        m=m,
    )
    if not problem:
        verdict = M(
            "The equations' errors are related ({p}, below {a}); the strongest link is {pair}, correlation {r}.",
            "Galat antar persamaan saling terkait ({p}, di bawah {a}); hubungan terkuat {pair}, korelasi {ri}.",
            p=pp(p),
            a=f"{alpha:g}",
            pair=strongest[0],
            r=num(strongest[1]),
            ri=num_id(strongest[1]),
        )
        meaning = M(
            "Something that pushes one equation also pushes the others. Estimating them together uses that link "
            "and gives smaller standard errors than one by one.",
            "Sesuatu yang mendorong satu persamaan juga mendorong persamaan lain. Mengestimasinya bersama-sama "
            "memanfaatkan hubungan itu dan memberi standard error lebih kecil daripada satu per satu.",
        )
        nxt = M(
            "Keep the system estimator and report this test as the reason for using it.",
            "Pertahankan estimator sistem dan laporkan uji ini sebagai alasan memakainya.",
        )
    else:
        verdict = M(
            "No clear sign that the equations' errors are related ({p}, not below {a}).",
            "Tidak ada tanda jelas bahwa galat antar persamaan terkait ({p}, tidak di bawah {a}).",
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Estimating the equations together gains little over estimating them one by one, and it spreads any "
            "mistake in one equation to the others.",
            "Mengestimasi persamaan bersama-sama hampir tidak lebih baik daripada satu per satu, dan bisa menyebarkan "
            "kesalahan di satu persamaan ke persamaan lain.",
        )
        nxt = M(
            "Equation-by-equation OLS (or 2SLS) is a fine, simpler choice. Report both if your field expects SUR.",
            "OLS (atau 2SLS) per persamaan adalah pilihan yang baik dan lebih sederhana. Laporkan keduanya bila "
            "bidang Anda biasa memakai SUR.",
        )
    return make_result(
        test="Breusch-Pagan LM test (are the equations' errors related?)",
        key="equation_independence",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=lm,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="LM",
        details={"df": df, "correlations": pairs, "nobs": t},
    )


def _panel_index(model) -> np.ndarray:
    return np.asarray(model.model.dependent.index.get_level_values(0))


def fd_serial_correlation(model, alpha: float = 0.05) -> Result:
    """Wooldridge (2010, Sec. 10.6.3) test for serial correlation in a first-difference panel model.

    Regresses each first-difference residual on the one before it (same
    unit), with standard errors clustered by unit, as R's
    ``plm::pwfdtest`` does. Two questions are answered:

    - rho = 0: are the differenced errors unrelated? Then first differences
      is the efficient choice (the verdict).
    - rho = -0.5: are the original errors unrelated? Then fixed effects
      would be the efficient choice (``details["f_fe"]``).

    Parameters
    ----------
    model : fitted ``linearmodels.panel.FirstDifferenceOLS`` results
    alpha : float, default 0.05
    """
    alpha = check_alpha(alpha)
    if kind_of(model) != "panel_fd":
        raise TypeError(
            "fd_serial_correlation() needs a fitted FirstDifferenceOLS model from linearmodels.panel."
        )
    e = model.resids
    units = np.asarray(e.index.get_level_values(0))
    vals = np.asarray(e, dtype=float)
    y, x, g = [], [], []
    for i in range(1, vals.size):
        if units[i] == units[i - 1]:
            y.append(vals[i])
            x.append(vals[i - 1])
            g.append(units[i])
    y_a, x_a, g_a = np.asarray(y), np.asarray(x), np.asarray(g)
    if y_a.size < 10:
        raise ValueError("too few periods per unit to test (each unit needs at least three periods).")
    X = np.column_stack([np.ones_like(x_a), x_a])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y_a
    u = y_a - X @ b
    meat = np.zeros((2, 2))
    for unit in np.unique(g_a):
        s = X[g_a == unit].T @ u[g_a == unit]
        meat += np.outer(s, s)
    vcov = xtx_inv @ meat @ xtx_inv
    se = float(np.sqrt(vcov[1, 1]))
    df2 = int(y_a.size - 2)
    f0 = float(((b[1] - 0.0) / se) ** 2)
    f_fe = float(((b[1] + 0.5) / se) ** 2)
    p0 = float(stats.f.sf(f0, 1, df2))
    p_fe = float(stats.f.sf(f_fe, 1, df2))
    rho = float(b[1])
    problem = p0 < alpha
    checks = M(
        "Whether the changes in the errors are related from one period to the next. First differencing works best "
        "when they are not.",
        "Apakah perubahan galat terkait dari satu periode ke periode berikutnya. First differencing paling baik "
        "bila tidak terkait.",
    )
    if problem:
        better_fe = p_fe >= alpha
        verdict = M(
            "The changes in the errors are related over time (correlation {r}; {p}, below {a}).",
            "Perubahan galat terkait dari waktu ke waktu (korelasi {ri}; {p}, di bawah {a}).",
            r=num(rho),
            ri=num_id(rho),
            p=pp(p0),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The usual standard errors are off."
            + (
                " A correlation near -0.5 means the original errors were unrelated, so fixed effects is the more "
                "precise estimator here."
                if better_fe
                else ""
            ),
            "Standard error biasa meleset."
            + (
                " Korelasi mendekati -0,5 berarti galat aslinya tidak terkait, jadi fixed effects adalah estimator "
                "yang lebih presisi di sini."
                if better_fe
                else ""
            ),
        )
        nxt = M(
            "Re-fit with standard errors clustered by unit: .fit(cov_type='clustered', cluster_entity=True)."
            + (" Also fit PanelOLS with entity_effects=True and compare." if better_fe else ""),
            "Estimasi ulang dengan standard error yang di-cluster per unit: .fit(cov_type='clustered', "
            "cluster_entity=True)."
            + (" Estimasi juga PanelOLS dengan entity_effects=True lalu bandingkan." if better_fe else ""),
        )
    else:
        verdict = M(
            "No clear sign that the changes in the errors are related over time (correlation {r}; {p}, not below "
            "{a}).",
            "Tidak ada tanda jelas bahwa perubahan galat terkait dari waktu ke waktu (korelasi {ri}; {p}, tidak di "
            "bawah {a}).",
            r=num(rho),
            ri=num_id(rho),
            p=pp(p0),
            a=f"{alpha:g}",
        )
        meaning = M(
            "First differencing suits these data: it is more precise here than fixed effects would be.",
            "First differencing cocok untuk data ini: di sini lebih presisi daripada fixed effects.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Wooldridge test for first-difference panels (serial correlation)",
        key="fd_serial",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=f0,
        p_value=p0,
        alpha=alpha,
        problem=problem,
        statistic_name="F",
        details={"rho": rho, "df": (1, df2), "f_fe": f_fe, "p_value_fe": p_fe},
        guide=guide_for("panel"),
    )


def _title(model) -> str:
    n = getattr(model, "nobs", None)
    try:
        return f"Checks for this model (n = {int(n)})" if n is not None else "Checks for this model"
    except (TypeError, ValueError):
        return "Checks for this model"


def _dep_name(obj) -> str:
    """The outcome's name for a system equation (a string) or a panel model (a PanelData)."""
    dep = getattr(obj, "dependent", None)
    if isinstance(dep, str):
        return dep
    names = getattr(dep, "vars", None) or getattr(dep, "cols", None)
    return str(names[0]) if names else "y"


def explain_system(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a SUR or 3SLS system from linearmodels."""
    kind = kind_of(model)
    z = stats.norm.ppf(1 - alpha / 2)
    coefs = []
    fit = []
    endog_all: set[str] = set()
    for eq_name, eq in model.equations.items():
        y = _dep_name(eq)
        endog = []
        try:
            endog = [str(c) for c in model.model._equations[eq_name]["endog"].columns]
        except Exception:  # noqa: BLE001 - SUR has no endogenous variables
            endog = []
        endog_all |= set(endog)
        for term in eq.params.index:
            t = str(term)
            if t in ("Intercept", "const"):
                continue
            b = float(eq.params[term])
            s = float(eq.std_errors[term])
            lo, hi = b - z * s, b + z * s
            d = ("higher", "lebih tinggi") if b >= 0 else ("lower", "lebih rendah")
            inst = t in endog
            sent = M(
                "{e}: each one-unit increase in {t}{i} goes with {y} {b} {d}, holding the equation's other "
                "predictors fixed{c}.",
                "{e}: setiap kenaikan satu unit pada {t}{ii} sejalan dengan {y} {bi} {di}, dengan prediktor lain "
                "dalam persamaan ini tetap{c}.",
                e=eq_name,
                t=t,
                y=y,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=d[0],
                di=d[1],
                c=ci_msg(lo, hi, alpha),
                i=" (instrumented, so this is a cause-and-effect estimate if the instruments are valid)"
                if inst
                else "",
                ii=" (diinstrumenkan, jadi ini estimasi sebab-akibat bila instrumennya valid)"
                if inst
                else "",
            )
            coefs.append(coef(f"{eq_name}: {t}", b, lo, hi, float(eq.pvalues[term]), alpha, sent))
        r2 = float(getattr(eq, "rsquared", float("nan")))
        if np.isfinite(r2):
            fit.append(
                M(
                    "{e} equation: the predictors explain {r}% of the variation in {y}.",
                    "Persamaan {e}: prediktor menjelaskan {ri}% variasi pada {y}.",
                    e=eq_name,
                    r=num(100 * r2, 0),
                    ri=num_id(100 * r2, 0),
                    y=y,
                )
            )
    m = len(model.equations)
    if kind == "sur":
        label = M(
            f"Seemingly unrelated regressions (SUR), {m} equations",
            f"Seemingly unrelated regressions (SUR), {m} persamaan",
        )
        about = M(
            "SUR estimates several regressions together. Each has its own outcome and predictors, but their errors "
            "may be related, for example because the same shocks hit every equation. Using that link makes the "
            "estimates more precise.",
            "SUR mengestimasi beberapa regresi bersama-sama. Masing-masing punya variabel terikat dan prediktor "
            "sendiri, tetapi galatnya bisa terkait, misalnya karena guncangan yang sama mengenai semua persamaan. "
            "Memakai hubungan itu membuat estimasi lebih presisi.",
        )
    else:
        label = M(
            f"Three-stage least squares (3SLS), {m} equations",
            f"Three-stage least squares (3SLS), {m} persamaan",
        )
        about = M(
            "3SLS estimates a system of equations in which some predictors are themselves outcomes of the system "
            "(for example price in a demand and supply model). It uses instruments for those, as 2SLS does, and "
            "also uses the link between the equations' errors, as SUR does.",
            "3SLS mengestimasi sistem persamaan yang sebagian prediktornya juga hasil dari sistem itu (misalnya "
            "harga dalam model permintaan dan penawaran). Model ini memakai instrumen untuk prediktor tersebut, "
            "seperti 2SLS, dan memakai hubungan galat antar persamaan, seperti SUR.",
        )
    reading = M(
        "Read each coefficient within its own equation. The coefficients are the same kind as in ordinary "
        "regression; what the system adds is precision.",
        "Baca setiap koefisien di dalam persamaannya sendiri. Koefisiennya sama jenisnya dengan regresi biasa; yang "
        "ditambahkan sistem adalah presisi.",
    )
    if kind == "3sls":
        reading = M(
            reading.en
            + " Instrumented coefficients are cause-and-effect estimates only if the instruments are "
            "valid and strong; a mistake in one equation can spread to the others, so check each equation with 2SLS "
            "too.",
            reading.id
            + " Koefisien yang diinstrumenkan adalah estimasi sebab-akibat hanya bila instrumennya valid "
            "dan kuat; kesalahan di satu persamaan bisa menyebar ke persamaan lain, jadi periksa juga tiap persamaan "
            "dengan 2SLS.",
        )
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        run(results, notes, "Breusch-Pagan LM", equation_independence, model, alpha=alpha)
        notes.append(
            note(
                "To test a restriction across equations (for example that two coefficients are equal), use "
                "model.wald_test(formula='demand_price = supply_price').",
                "Untuk menguji batasan antar persamaan (misalnya dua koefisien sama), gunakan "
                "model.wald_test(formula='demand_price = supply_price').",
            )
        )
    return report(
        model=label,
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
    )


def explain_fd(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a first-difference panel regression from linearmodels."""
    y = _dep_name(model.model)
    params, pvals = model.params, model.pvalues
    ci = model.conf_int(level=1 - alpha)
    coefs = []
    for term in params.index:
        t = str(term)
        b = float(params[term])
        lo, hi = float(ci.loc[term].iloc[0]), float(ci.loc[term].iloc[1])
        d = ("more", "lebih banyak") if b >= 0 else ("less", "lebih sedikit")
        sent = M(
            "{t}: when {t} rises by one unit from one period to the next within the same unit, {y} changes by "
            "{b} {d}, holding the other predictors' changes fixed{c}.",
            "{t}: ketika {t} naik satu unit dari satu periode ke periode berikutnya pada unit yang sama, {y} berubah "
            "{bi} {di}, dengan perubahan prediktor lain tetap{c}.",
            t=t,
            y=y,
            b=num(abs(b)),
            bi=num_id(abs(b)),
            d=d[0],
            di=d[1],
            c=ci_msg(lo, hi, alpha),
        )
        coefs.append(coef(t, b, lo, hi, float(pvals[term]), alpha, sent))
    about = M(
        "First differences compares each unit with itself one period earlier: every variable becomes its change "
        "from the period before. Anything about a unit that never changes drops out, even if you did not measure "
        "it.",
        "First difference membandingkan setiap unit dengan dirinya sendiri satu periode sebelumnya: setiap "
        "variabel menjadi perubahannya dari periode sebelumnya. Apa pun tentang unit yang tidak pernah berubah "
        "hilang, bahkan jika tidak Anda ukur.",
    )
    reading = M(
        "Each coefficient links a change in a predictor to a change in {y} within the same unit. Predictors that "
        "never change within a unit cannot be estimated.",
        "Setiap koefisien menghubungkan perubahan prediktor dengan perubahan {y} pada unit yang sama. Prediktor yang "
        "tidak pernah berubah di dalam unit tidak bisa diestimasi.",
        y=y,
    )
    fit = []
    r2 = float(getattr(model, "rsquared", float("nan")))
    if np.isfinite(r2):
        fit.append(
            M(
                "The changes in the predictors explain {r}% of the changes in {y}.",
                "Perubahan prediktor menjelaskan {ri}% perubahan pada {y}.",
                r=num(100 * r2, 0),
                ri=num_id(100 * r2, 0),
                y=y,
            )
        )
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        run(results, notes, "Wooldridge first-difference test", fd_serial_correlation, model, alpha=alpha)
        notes.append(
            note(
                "To compare with fixed effects, fit PanelOLS(..., entity_effects=True) on the same data. With two "
                "periods the two give the same answer.",
                "Untuk membandingkan dengan fixed effects, estimasi PanelOLS(..., entity_effects=True) pada data yang "
                "sama. Dengan dua periode, keduanya memberi jawaban yang sama.",
            )
        )
    return report(
        model=M("First-difference panel regression", "Regresi panel first-difference"),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
    )


READERS = {"sur": explain_system, "3sls": explain_system, "panel_fd": explain_fd}
