"""Plain-language readings and checks for time series models (added in 0.4.0).

:func:`plainmetrics.explain` uses this module for:

- ARIMA, SARIMA and ARIMAX models (statsmodels ``ARIMA`` and ``SARIMAX``),
- vector autoregressions (``VAR``), with Granger causality, impulse
  responses and forecast error variance decompositions,
- vector error-correction models (``VECM``),
- autoregressive distributed lag models (``ARDL`` and ``UECM``), with the
  Pesaran, Shin and Smith (2001) bounds test,
- GARCH-family volatility models from the ``arch`` package (GARCH, GJR,
  TARCH, EGARCH and others),
- Markov switching regressions and autoregressions (``MarkovRegression``,
  ``MarkovAutoregression``).

The checks here are ordinary functions too, so they can be run on their
own: :func:`arch_lm`, :func:`stability`, :func:`portmanteau`,
:func:`var_normality`, :func:`bounds_test`, :func:`coint_rank`,
:func:`garch_persistence`, :func:`sign_bias` and :func:`regime_clarity`.
"""

from __future__ import annotations

import contextlib
import io
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._advice_core import Msg
from ._compat import check_alpha
from ._ext import (
    Residuals,
    ci_msg,
    coef,
    default_lags,
    finite,
    make_result,
    note,
    num,
    num_id,
    pp,
    register_report_pattern,
    register_test,
    report,
    run,
)
from ._model_report import ModelReport
from ._result import Result
from .guides import guide_for

M = Msg

# ---------------------------------------------------------------------------------------------
# Which time series model is this?
# ---------------------------------------------------------------------------------------------


def kind_of(model) -> str | None:
    """The kind of time series model, or None if it is not one this module reads."""
    inner = getattr(model, "model", None)
    cls = type(inner).__name__
    rcls = type(model).__name__
    if cls in ("ARIMA", "SARIMAX"):
        return "arima"
    if cls == "VAR" and hasattr(model, "k_ar"):
        return "var"
    if rcls == "VECMResults":
        return "vecm"
    if cls == "UECM":
        return "uecm"
    if cls == "ARDL":
        return "ardl"
    if rcls == "ARCHModelResult" or rcls == "ARCHModelFixedResult":
        return "garch"
    if cls in ("MarkovRegression", "MarkovAutoregression"):
        return "markov"
    return None


# ---------------------------------------------------------------------------------------------
# Registered names (Indonesian) and "how to read it" text for the new checks
# ---------------------------------------------------------------------------------------------

register_test(
    "arch_lm",
    "Engle's ARCH LM test (volatility clustering)",
    "Uji ARCH LM Engle (pengelompokan volatilitas)",
    "the size of the errors is unrelated to the size of earlier errors (no ARCH effects)",
    "besar galat tidak terkait dengan besar galat sebelumnya (tidak ada efek ARCH)",
)
register_test(
    "ts_stability",
    "Stability check (roots of the model)",
    "Pemeriksaan stabilitas (akar model)",
    rule_en="every root must lie outside the unit circle (modulus above 1) for an ARMA model, or inside it "
    "(modulus below 1) for the eigenvalues of a VAR",
    rule_id="setiap akar harus berada di luar lingkaran satuan (modulus di atas 1) untuk model ARMA, atau di "
    "dalamnya (modulus di bawah 1) untuk nilai eigen VAR",
)
register_test(
    "portmanteau",
    "Portmanteau test (autocorrelation left in the system)",
    "Uji portmanteau (autokorelasi yang tersisa di sistem)",
    "the errors of all equations are unrelated to their own and each other's past values",
    "galat semua persamaan tidak terkait dengan nilai masa lalunya sendiri maupun satu sama lain",
)
register_test(
    "var_normality",
    "Multivariate Jarque-Bera test (normality of the system's errors)",
    "Uji Jarque-Bera multivariat (normalitas galat sistem)",
    "the errors of all equations together follow a bell shape",
    "galat semua persamaan bersama-sama berbentuk lonceng",
)
register_test(
    "bounds_test",
    "Bounds test (long-run link, Pesaran-Shin-Smith)",
    "Uji bounds (hubungan jangka panjang, Pesaran-Shin-Smith)",
    "there is no long-run link between the outcome and the predictors",
    "tidak ada hubungan jangka panjang antara variabel terikat dan prediktor",
)
register_test(
    "coint_rank",
    "Cointegration rank check (Johansen trace test)",
    "Pemeriksaan rank kointegrasi (uji trace Johansen)",
    "the series have no long-run link, then at most one, and so on",
    "deret-deret tidak punya hubungan jangka panjang, lalu paling banyak satu, dan seterusnya",
)
register_test(
    "mcleod_li",
    "McLeod-Li test (volatility clustering left over)",
    "Uji McLeod-Li (sisa pengelompokan volatilitas)",
    "the squared errors are unrelated to earlier squared errors",
    "kuadrat galat tidak terkait dengan kuadrat galat sebelumnya",
)
register_test(
    "garch_persistence",
    "Volatility persistence check (GARCH)",
    "Pemeriksaan persistensi volatilitas (GARCH)",
    rule_en="persistence must be below 1 for the variance to settle; above about 0.98 a shock fades very slowly",
    rule_id="persistensi harus di bawah 1 agar varians stabil; di atas sekitar 0,98 guncangan memudar sangat lambat",
)
register_test(
    "sign_bias",
    "Engle-Ng sign bias test (do good and bad news move risk differently?)",
    "Uji sign bias Engle-Ng (apakah kabar baik dan buruk menggerakkan risiko secara berbeda?)",
    "good and bad news of the same size change the risk by the same amount, as the model assumes",
    "kabar baik dan buruk berukuran sama mengubah risiko sebesar yang sama, sesuai anggapan model",
)
register_test(
    "regime_clarity",
    "Regime classification measure (how clearly the regimes separate)",
    "Ukuran klasifikasi rezim (seberapa jelas rezim terpisah)",
    rule_en="an RCM of 0 means every period clearly belongs to one regime and 100 means no separation; "
    "below 50 is usually taken as clear (Ang and Bekaert, 2002)",
    rule_id="RCM 0 berarti setiap periode jelas masuk satu rezim dan 100 berarti tidak terpisah sama sekali; "
    "di bawah 50 biasanya dianggap jelas (Ang dan Bekaert, 2002)",
)
register_test(
    "var_granger",
    "Granger causality in the VAR (who helps predict whom)",
    "Kausalitas Granger dalam VAR (siapa membantu memprediksi siapa)",
    "the past of one series adds nothing to predicting another",
    "masa lalu satu deret tidak menambah apa pun untuk memprediksi deret lain",
)


register_report_pattern(
    r"^The first (\d+) residual\(s\) were left out of the checks: they come from the start-up of the "
    r"differencing and say nothing about the model\.$",
    r"\1 residual pertama tidak dipakai dalam pemeriksaan: residual itu berasal dari awal proses differencing dan "
    r"tidak mengatakan apa pun tentang model.",
)
register_report_pattern(
    r"^Lag length: the model uses (\d+)\. AIC would pick (\S+), BIC (\S+) and HQIC (\S+)\. BIC tends to pick "
    r"short models, AIC longer ones\.$",
    r"Panjang lag: model memakai \1. AIC akan memilih \2, BIC \3 dan HQIC \4. BIC cenderung memilih model "
    r"pendek, AIC yang lebih panjang.",
)
register_report_pattern(
    r"^The bell-shape \(Jarque-Bera\) check was not run: the model already uses a non-normal error distribution "
    r"\((\w+)\), chosen because extreme periods are common\.$",
    r"Pemeriksaan bentuk lonceng (Jarque-Bera) tidak dijalankan: model sudah memakai distribusi galat tidak normal "
    r"(\1), yang dipilih karena periode ekstrem sering terjadi.",
)


def _series(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[np.isfinite(a)]


# ---------------------------------------------------------------------------------------------
# Checks that work on their own
# ---------------------------------------------------------------------------------------------


def arch_lm(model_or_series, lags: int | None = None, alpha: float = 0.05, name: str | None = None) -> Result:
    """Engle's ARCH LM test: do large errors come in clusters?

    Regresses the squared errors on their own past values and reports
    ``n * R-squared``, which is chi-squared with ``lags`` degrees of freedom
    when there are no ARCH effects (Engle, 1982).

    Parameters
    ----------
    model_or_series : fitted model or array-like
        A fitted model (its residuals are tested; for a GARCH model from
        ``arch``, the standardized residuals) or a series of numbers.
    lags : int, optional
        How many past squared errors to use. Defaults to ``min(10, n // 5)``.
    alpha : float, default 0.05
    name : str, optional
        A name to use in the verdict, such as the equation in a VAR.

    Returns
    -------
    Result

    Examples
    --------
    >>> pm.arch_lm(returns)  # doctest: +SKIP
    """
    from statsmodels.stats.diagnostic import het_arch

    alpha = check_alpha(alpha)
    what_en, what_id = "the errors (residuals)", "galat (residual)"
    if type(model_or_series).__name__.startswith("ARCHModel"):
        x = _series(model_or_series.std_resid)
        what_en, what_id = "the standardized errors", "galat terstandar"
    elif hasattr(model_or_series, "resid"):
        x = _series(model_or_series.resid)
        burn = int(getattr(model_or_series, "loglikelihood_burn", 0) or 0)
        x = x[burn:]
    else:
        x = _series(model_or_series)
        what_en, what_id = "the series", "deret ini"
    if name:
        what_en, what_id = f"the errors of {name}", f"galat {name}"
    if x.size < 20:
        raise ValueError(f"the ARCH LM test needs at least 20 values; got {x.size}.")
    if lags is None:
        lags = default_lags(x.size)
    lags = int(lags)
    if lags < 1:
        raise ValueError("lags must be at least 1.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            lm, lm_p, f, f_p = het_arch(x - x.mean(), nlags=lags, ddof=0)
        except TypeError:  # pragma: no cover - very old statsmodels
            lm, lm_p, f, f_p = het_arch(x - x.mean(), nlags=lags)
    problem = bool(lm_p < alpha)
    checks = M(
        "Whether large errors come in clusters: calm periods followed by calm ones and wild periods by wild "
        "ones. This is called volatility clustering, or ARCH effects.",
        "Apakah galat besar datang berkelompok: periode tenang diikuti periode tenang dan periode bergejolak "
        "diikuti periode bergejolak. Ini disebut pengelompokan volatilitas, atau efek ARCH.",
    )
    if problem:
        verdict = M(
            "Large values in {w} come in clusters ({p}, below {a}).",
            "Nilai besar pada {wi} datang berkelompok ({p}, di bawah {a}).",
            w=what_en,
            wi=what_id,
            p=pp(lm_p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The size of the risk changes over time. Forecast intervals that assume a fixed spread are too "
            "wide in calm times and too narrow in wild times.",
            "Besar risiko berubah dari waktu ke waktu. Selang prediksi yang menganggap sebaran tetap terlalu "
            "lebar saat tenang dan terlalu sempit saat bergejolak.",
        )
        nxt = M(
            "Model the changing spread with a GARCH model, for example arch_model(y, vol='GARCH', p=1, q=1) "
            "from the arch package, then run pm.explain() on it. For a regression, robust standard errors "
            "protect the p-values.",
            "Modelkan sebaran yang berubah dengan model GARCH, misalnya arch_model(y, vol='GARCH', p=1, q=1) "
            "dari paket arch, lalu jalankan pm.explain() padanya. Untuk regresi, standard error robust "
            "melindungi p-value.",
        )
    else:
        verdict = M(
            "No clear sign that large values in {w} come in clusters ({p}, not below {a}).",
            "Tidak ada tanda jelas bahwa nilai besar pada {wi} datang berkelompok ({p}, tidak di bawah {a}).",
            w=what_en,
            wi=what_id,
            p=pp(lm_p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The spread looks steady over time, so a fixed-spread model is fine on this point.",
            "Sebaran tampak stabil dari waktu ke waktu, jadi model dengan sebaran tetap layak dari sisi ini.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Engle's ARCH LM test (volatility clustering)",
        key="arch_lm",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=lm,
        p_value=lm_p,
        alpha=alpha,
        problem=problem,
        statistic_name="LM",
        details={"lags": lags, "f_statistic": float(f), "f_p_value": float(f_p), "nobs": int(x.size)},
    )


def _roots_result(kind: str, ar: np.ndarray, ma: np.ndarray, eig: np.ndarray | None = None) -> Result:
    """Stability of an ARMA model (AR and MA roots) or a VAR (companion eigenvalues)."""
    checks = M(
        "Whether the model is stable: after a shock, does the series settle back down, or could it drift off "
        "or explode? Each root's distance from the unit circle (its modulus) tells.",
        "Apakah model stabil: setelah guncangan, apakah deret kembali tenang, atau bisa melenceng atau meledak? "
        "Jarak setiap akar dari lingkaran satuan (modulusnya) menjawabnya.",
    )
    if eig is not None:
        mod = np.abs(eig)
        worst = float(mod.max()) if mod.size else 0.0
        bad = worst >= 1.0
        near = (not bad) and worst > 0.98
        details: dict[str, Any] = {"largest_modulus": worst, "moduli": [float(m) for m in np.sort(mod)[::-1]]}
        if bad:
            verdict = M(
                "The VAR is not stable: the largest eigenvalue has modulus {w}, at or above 1.",
                "VAR tidak stabil: nilai eigen terbesar bermodulus {wi}, sama dengan atau di atas 1.",
                w=num(worst),
                wi=num_id(worst),
            )
            meaning = M(
                "Shocks never die out, so impulse responses, forecast error shares and Granger tests are not "
                "reliable. This usually means some series wander (have a unit root).",
                "Guncangan tidak pernah hilang, jadi respons impuls, porsi galat prediksi dan uji Granger tidak "
                "andal. Biasanya ini berarti ada deret yang mengembara (memiliki unit root).",
            )
            nxt = M(
                "Test each series with pm.stationarity(). Difference the ones that wander, or, if they share a "
                "long-run link (pm.johansen), fit a VECM instead.",
                "Uji setiap deret dengan pm.stationarity(). Lakukan differencing pada yang mengembara, atau jika "
                "deret-deret punya hubungan jangka panjang (pm.johansen), estimasi VECM.",
            )
        else:
            verdict = M(
                "The VAR is stable: every eigenvalue has modulus below 1 (largest {w}).",
                "VAR stabil: setiap nilai eigen bermodulus di bawah 1 (terbesar {wi}).",
                w=num(worst),
                wi=num_id(worst),
            )
            meaning = M(
                "Shocks fade out over time, so impulse responses and forecasts settle down."
                + (" The largest one is close to 1, so shocks fade slowly." if near else ""),
                "Guncangan memudar seiring waktu, jadi respons impuls dan prediksi akan stabil."
                + (" Yang terbesar mendekati 1, jadi guncangan memudar perlahan." if near else ""),
            )
            nxt = M(
                "No change needed for this issue.",
                "Tidak perlu perubahan untuk masalah ini.",
            )
        problem: bool | None = bool(bad)
        stat: float | None = worst
        name = "largest modulus"
    else:
        ar_mod = np.abs(ar) if ar.size else np.array([])
        ma_mod = np.abs(ma) if ma.size else np.array([])
        ar_min = float(ar_mod.min()) if ar_mod.size else None
        ma_min = float(ma_mod.min()) if ma_mod.size else None
        ar_bad = ar_min is not None and ar_min <= 1.0
        ma_bad = ma_min is not None and ma_min <= 1.0
        ar_near = ar_min is not None and not ar_bad and ar_min < 1.05
        ma_near = ma_min is not None and not ma_bad and ma_min < 1.05
        details = {
            "smallest_ar_modulus": ar_min,
            "smallest_ma_modulus": ma_min,
            "ar_moduli": [float(m) for m in np.sort(ar_mod)],
            "ma_moduli": [float(m) for m in np.sort(ma_mod)],
        }
        parts_en, parts_id = [], []
        if ar_min is not None:
            parts_en.append(f"smallest AR root modulus {num(ar_min)}")
            parts_id.append(f"modulus akar AR terkecil {num_id(ar_min)}")
        if ma_min is not None:
            parts_en.append(f"smallest MA root modulus {num(ma_min)}")
            parts_id.append(f"modulus akar MA terkecil {num_id(ma_min)}")
        nums_en = "; ".join(parts_en) or "no AR or MA terms"
        nums_id = "; ".join(parts_id) or "tidak ada suku AR atau MA"
        if ar_bad or ma_bad:
            problem = True
            verdict = M(
                "The model is at the edge of what it can handle ({n}).",
                "Model berada di batas yang bisa ditanganinya ({ni}).",
                n=nums_en,
                ni=nums_id,
            )
            meaning = M(
                (
                    "An AR root on or inside the unit circle means the series wanders, so it needs one more "
                    "difference. "
                    if ar_bad
                    else ""
                )
                + (
                    "An MA root on or inside the unit circle means the model is not invertible, which often "
                    "comes from differencing a series that was already steady."
                    if ma_bad
                    else ""
                ),
                (
                    "Akar AR pada atau di dalam lingkaran satuan berarti deret mengembara, jadi perlu satu kali "
                    "differencing lagi. "
                    if ar_bad
                    else ""
                )
                + (
                    "Akar MA pada atau di dalam lingkaran satuan berarti model tidak invertibel, yang sering "
                    "terjadi karena differencing deret yang sebenarnya sudah stabil."
                    if ma_bad
                    else ""
                ),
            )
            nxt = M(
                "Check pm.stationarity() on the series. Add a difference (d + 1) if an AR root is the issue, or "
                "remove one if an MA root is.",
                "Periksa pm.stationarity() pada deret. Tambah satu differencing (d + 1) jika masalahnya akar AR, "
                "atau kurangi satu jika masalahnya akar MA.",
            )
        else:
            problem = None if (ar_near or ma_near) else False
            verdict = M(
                "The model is stable and invertible ({n})."
                + (" A root is close to 1, so treat it with care." if problem is None else ""),
                "Model stabil dan invertibel ({ni})."
                + (
                    " Ada akar yang mendekati 1, jadi perlakukan dengan hati-hati." if problem is None else ""
                ),
                n=nums_en,
                ni=nums_id,
            )
            meaning = M(
                "After a shock the series settles back to its usual path, and the past surprises can be recovered "
                "from the data, so forecasts are well behaved."
                + (
                    " A root this close to 1 can mean the series is close to wandering (a unit root)."
                    if ar_near
                    else ""
                )
                + (
                    " An MA root this close to 1 can mean the series was differenced once too often."
                    if ma_near
                    else ""
                ),
                "Setelah guncangan deret kembali ke jalur biasanya, dan kejutan masa lalu bisa dipulihkan dari "
                "data, jadi prediksi berperilaku baik."
                + (
                    " Akar sedekat ini dengan 1 bisa berarti deret hampir mengembara (unit root)."
                    if ar_near
                    else ""
                )
                + (
                    " Akar MA sedekat ini dengan 1 bisa berarti deret di-differencing satu kali terlalu banyak."
                    if ma_near
                    else ""
                ),
            )
            nxt = M(
                "No change needed for this issue."
                if problem is False
                else "Compare with a model with one more (or one less) difference, using pm.stationarity() and AIC.",
                "Tidak perlu perubahan untuk masalah ini."
                if problem is False
                else "Bandingkan dengan model dengan satu differencing lebih (atau kurang), memakai "
                "pm.stationarity() dan AIC.",
            )
        mins = [m for m in (ar_min, ma_min) if m is not None]
        stat = min(mins) if mins else None
        name = "smallest modulus"
    details["model"] = kind
    return make_result(
        test="Stability check (roots of the model)",
        key="ts_stability",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=stat,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name=name,
        details=details,
    )


def _poly_roots(params, prefix: str, step: int, sign: float) -> np.ndarray:
    """Roots of 1 + sign * (c1 z + c2 z^2 + ...) where c_k is the parameter ``prefix + k*step``."""
    lags = sorted(int(str(n)[len(prefix) :]) for n in params.index if str(n).startswith(prefix))
    if not lags:
        return np.array([], dtype=complex)
    order = max(lags) // step
    poly = np.zeros(order + 1)
    poly[0] = 1.0
    for lag in lags:
        poly[lag // step] = sign * float(params[f"{prefix}{lag}"])
    return np.roots(poly[::-1]) if order else np.array([], dtype=complex)


def _arma_roots(model) -> tuple[np.ndarray, np.ndarray]:
    """AR and MA roots, with each seasonal factor measured in seasons (so (1 - 0.5B^12) has root 2, not 1.06)."""
    params = _named(model, model.params)
    s = int(getattr(model.model, "seasonal_order", (0, 0, 0, 0))[3] or 1)
    ar = np.concatenate([_poly_roots(params, "ar.L", 1, -1.0), _poly_roots(params, "ar.S.L", s, -1.0)])
    ma = np.concatenate([_poly_roots(params, "ma.L", 1, 1.0), _poly_roots(params, "ma.S.L", s, 1.0)])
    return ar, ma


def stability(model) -> Result:
    """Is a fitted ARIMA or VAR model stable?

    For an ARIMA-type model, checks that the AR roots lie outside the unit
    circle (the model is stationary after differencing) and that the MA
    roots do too (it is invertible). For a VAR, checks that every eigenvalue
    of the companion matrix lies inside the unit circle (Lutkepohl, 2005,
    Ch. 2).

    Parameters
    ----------
    model : fitted statsmodels ARIMA, SARIMAX or VAR results

    Returns
    -------
    Result
    """
    kind = kind_of(model)
    if kind == "var":
        k = model.neqs
        p = model.k_ar
        A = np.asarray(model.coefs)  # (p, k, k)
        comp = np.zeros((k * p, k * p))
        comp[:k, :] = np.hstack(list(A))
        if p > 1:
            comp[k:, :-k] = np.eye(k * (p - 1))
        eig = np.linalg.eigvals(comp)
        return _roots_result("var", np.array([]), np.array([]), eig)
    if kind == "arima":
        ar, ma = _arma_roots(model)
        return _roots_result("arima", ar, ma)
    if kind == "ardl":
        ar = np.asarray(model.roots, dtype=complex).ravel()
        return _roots_result("ardl", ar, np.array([]))
    raise TypeError("stability() needs a fitted ARIMA, SARIMAX, ARDL or VAR model from statsmodels.")


def portmanteau(model, lags: int | None = None, adjusted: bool = True, alpha: float = 0.05) -> Result:
    """Portmanteau (multivariate Ljung-Box) test on the errors of a VAR or VECM.

    Parameters
    ----------
    model : fitted statsmodels VAR or VECM results
    lags : int, optional
        Lags to test. Defaults to ``max(10, k_ar + 2)``; it must be larger
        than the number of lags in the model.
    adjusted : bool, default True
        Use the small-sample adjusted statistic (Lutkepohl, 2005, Sec. 4.4.3),
        as R's ``vars::serial.test(type = "PT.adjusted")`` does.
    alpha : float, default 0.05
    """
    alpha = check_alpha(alpha)
    k_ar = int(getattr(model, "k_ar", 0) or (getattr(model, "k_ar_diff", 0) + 1))
    if lags is None:
        lags = max(10, k_ar + 2)
    lags = int(lags)
    if lags <= k_ar:
        raise ValueError(f"lags must be larger than the model's {k_ar} lags; got {lags}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = model.test_whiteness(nlags=lags, signif=alpha, adjusted=adjusted)
    stat, p, df = float(w.test_statistic), float(w.pvalue), int(w.df)
    problem = p < alpha
    checks = M(
        "Whether the errors of the whole system are still linked to earlier errors, in any equation or across "
        "equations. If they are, the model has missed part of the pattern over time.",
        "Apakah galat seluruh sistem masih terkait dengan galat sebelumnya, di persamaan mana pun atau antar "
        "persamaan. Jika ya, model melewatkan sebagian pola dari waktu ke waktu.",
    )
    if problem:
        verdict = M(
            "The errors are still linked to earlier errors within {h} periods ({p}, below {a}).",
            "Galat masih terkait dengan galat sebelumnya dalam {h} periode ({p}, di bawah {a}).",
            h=lags,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Some pattern over time is left in the errors, so standard errors, Granger tests and impulse "
            "responses can be off.",
            "Masih ada pola waktu yang tertinggal di galat, jadi standard error, uji Granger dan respons impuls "
            "bisa meleset.",
        )
        nxt = M(
            "Add lags (compare lag lengths with model.model.select_order(12)), or add a trend or seasonal "
            "dummies, and test again.",
            "Tambah lag (bandingkan panjang lag dengan model.model.select_order(12)), atau tambah tren atau "
            "dummy musiman, lalu uji lagi.",
        )
    else:
        verdict = M(
            "No clear sign that the errors are linked to earlier errors within {h} periods ({p}, not below {a}).",
            "Tidak ada tanda jelas bahwa galat terkait dengan galat sebelumnya dalam {h} periode ({p}, tidak di "
            "bawah {a}).",
            h=lags,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The model seems to have caught the pattern over time.",
            "Model tampaknya sudah menangkap pola dari waktu ke waktu.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Portmanteau test (autocorrelation left in the system)",
        key="portmanteau",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="Q",
        details={"lags": lags, "df": df, "adjusted": adjusted},
        guide=guide_for("autocorrelation"),
    )


def var_normality(model, alpha: float = 0.05) -> Result:
    """Multivariate Jarque-Bera test on the errors of a VAR or VECM (Lutkepohl, 2005, Sec. 4.5)."""
    alpha = check_alpha(alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = model.test_normality(signif=alpha)
    stat, p, df = float(t.test_statistic), float(t.pvalue), int(t.df)
    n = int(getattr(model, "nobs", 0) or 0)
    problem = p < alpha
    checks = M(
        "Whether the errors of all equations together follow a bell shape, looking at their skewness and how "
        "heavy their tails are.",
        "Apakah galat semua persamaan bersama-sama berbentuk lonceng, dilihat dari kemencengan dan tebal ekornya.",
    )
    if problem:
        verdict = M(
            "The errors do not follow a bell shape ({p}, below {a}).",
            "Galat tidak berbentuk lonceng ({p}, di bawah {a}).",
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Estimates stay usable, but intervals for forecasts and impulse responses that assume a bell shape "
            "can be off, more so with few observations. Often a few extreme periods cause it.",
            "Estimasi tetap bisa dipakai, tetapi selang untuk prediksi dan respons impuls yang menganggap bentuk "
            "lonceng bisa meleset, apalagi bila observasinya sedikit. Sering penyebabnya beberapa periode ekstrem.",
        )
        nxt = M(
            "Plot the errors (model.plot_acorr() and a histogram) and look for one-off events; a dummy for each "
            "can help. Bootstrap intervals (model.irf(10).plot(orth=True, repl=1000)) do not need a bell shape.",
            "Buat plot galat (model.plot_acorr() dan histogram) dan cari kejadian sekali saja; dummy untuk tiap "
            "kejadian bisa membantu. Selang bootstrap (model.irf(10).plot(orth=True, repl=1000)) tidak memerlukan "
            "bentuk lonceng.",
        )
    else:
        verdict = M(
            "No clear sign that the errors depart from a bell shape ({p}, not below {a}).",
            "Tidak ada tanda jelas bahwa galat menyimpang dari bentuk lonceng ({p}, tidak di bawah {a}).",
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Intervals that assume a bell shape are fine on this point.",
            "Selang yang menganggap bentuk lonceng layak dari sisi ini.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Multivariate Jarque-Bera test (normality of the system's errors)",
        key="var_normality",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="chi-squared",
        details={"df": df, "nobs": n},
        guide=guide_for("normality"),
    )


_CASES = {
    1: ("no constant and no trend", "tanpa konstanta dan tanpa tren"),
    2: ("a constant inside the long-run link", "konstanta di dalam hubungan jangka panjang"),
    3: ("a constant outside the long-run link", "konstanta di luar hubungan jangka panjang"),
    4: (
        "a constant, and a trend inside the long-run link",
        "konstanta, dan tren di dalam hubungan jangka panjang",
    ),
    5: (
        "a constant and a trend outside the long-run link",
        "konstanta dan tren di luar hubungan jangka panjang",
    ),
}


def _default_case(trend: str) -> int:
    return {"n": 1, "c": 3, "t": 5, "ct": 5}.get(trend, 3)


def bounds_test(model, case: int | None = None, alpha: float = 0.05) -> Result:
    """Pesaran, Shin and Smith (2001) bounds test for a long-run link.

    Works on an ARDL or UECM fit from statsmodels. The F statistic is
    compared with two sets of critical values: the lower bound assumes every
    predictor is steady (I(0)) and the upper bound assumes they all wander
    (I(1)). Above the upper bound there is a long-run link whatever the
    predictors are; below the lower bound there is none; in between the test
    cannot decide.

    Parameters
    ----------
    model : fitted statsmodels ARDL or UECM results
    case : int, optional
        Pesaran's case 1 to 5 for the constant and trend. Defaults to 3 for
        a model with a constant (``trend="c"``), 5 for ``"ct"`` and 1 for ``"n"``.
    alpha : float, default 0.05
        Used to pick the critical values (0.10, 0.05, 0.025 or 0.01).
    """
    from statsmodels.tsa.ardl import UECM

    alpha = check_alpha(alpha)
    kind = kind_of(model)
    if kind not in ("ardl", "uecm"):
        raise TypeError("bounds_test() needs a fitted ARDL or UECM model from statsmodels.tsa.ardl.")
    trend = str(getattr(model.model, "trend", "c"))
    if case is None:
        case = _default_case(trend)
    if case not in _CASES:
        raise ValueError("case must be 1, 2, 3, 4 or 5.")
    uecm = model
    if kind == "ardl":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            uecm = UECM.from_ardl(model.model).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = uecm.bounds_test(case=case)
    # statsmodels 0.15 renamed stat, crit_vals and p_values; read either.
    stat = float(getattr(bt, "statistic", getattr(bt, "stat", float("nan"))))
    crit = getattr(bt, "critical_values", None)
    if crit is None:
        crit = bt.crit_vals
    pvals = getattr(bt, "pvalue", None)
    if pvals is None:
        pvals = bt.p_values
    pct = np.asarray(crit.index, dtype=float)
    row = int(np.argmin(np.abs(pct - 100 * (1 - alpha))))
    level = round(1 - pct[row] / 100, 4)
    low, high = float(crit.iloc[row]["lower"]), float(crit.iloc[row]["upper"])
    p_upper, p_lower = float(pvals["upper"]), float(pvals["lower"])
    if stat > high:
        problem: bool | None = False
        verdict = M(
            "There is a long-run link: F = {f} is above the upper bound {hi} at the {lv}% level.",
            "Ada hubungan jangka panjang: F = {fi} berada di atas batas atas {hii} pada taraf {lv}%.",
            f=num(stat),
            fi=num_id(stat),
            hi=num(high),
            hii=num_id(high),
            lv=f"{level * 100:g}",
        )
        meaning = M(
            "The outcome and the predictors move together in the long run, whether the predictors are steady "
            "or wander. The long-run effects and the speed of adjustment can be read from the model.",
            "Variabel terikat dan prediktor bergerak bersama dalam jangka panjang, baik prediktornya stabil "
            "maupun mengembara. Efek jangka panjang dan kecepatan penyesuaian bisa dibaca dari model.",
        )
        nxt = M(
            "Report the long-run effects and the error-correction term (see the long-run section of "
            "pm.explain()).",
            "Laporkan efek jangka panjang dan suku koreksi kesalahan (lihat bagian jangka panjang di pm.explain()).",
        )
    elif stat < low:
        problem = True
        verdict = M(
            "No long-run link: F = {f} is below the lower bound {lo} at the {lv}% level.",
            "Tidak ada hubungan jangka panjang: F = {fi} berada di bawah batas bawah {loi} pada taraf {lv}%.",
            f=num(stat),
            fi=num_id(stat),
            lo=num(low),
            loi=num_id(low),
            lv=f"{level * 100:g}",
        )
        meaning = M(
            "The data give no evidence that the series settle into a shared long-run path, so the long-run "
            "effects in this model should not be reported.",
            "Data tidak memberi bukti bahwa deret-deret menuju jalur jangka panjang bersama, jadi efek jangka "
            "panjang dalam model ini sebaiknya tidak dilaporkan.",
        )
        nxt = M(
            "Model only the short run: an ARDL in differences, or check the lag lengths and case and test again.",
            "Modelkan jangka pendek saja: ARDL dalam diferensi, atau periksa panjang lag dan case lalu uji lagi.",
        )
    else:
        problem = None
        verdict = M(
            "The test cannot decide: F = {f} lies between the bounds {lo} and {hi} at the {lv}% level.",
            "Uji tidak bisa memutuskan: F = {fi} berada di antara batas {loi} dan {hii} pada taraf {lv}%.",
            f=num(stat),
            fi=num_id(stat),
            lo=num(low),
            loi=num_id(low),
            hi=num(high),
            hii=num_id(high),
            lv=f"{level * 100:g}",
        )
        meaning = M(
            "The answer depends on whether the predictors are steady or wander.",
            "Jawabannya bergantung pada apakah prediktor stabil atau mengembara.",
        )
        nxt = M(
            "Test each predictor with pm.stationarity(). If they all wander, read the result against the upper "
            "bound; if they are all steady, against the lower bound.",
            "Uji setiap prediktor dengan pm.stationarity(). Jika semuanya mengembara, bandingkan dengan batas "
            "atas; jika semuanya stabil, dengan batas bawah.",
        )
    case_en, case_id = _CASES[case]
    checks = M(
        "Whether the outcome and the predictors share a long-run link, without first having to decide whether "
        "each one is steady or wanders. Deterministic terms: case {c}, {ce}.",
        "Apakah variabel terikat dan prediktor punya hubungan jangka panjang, tanpa harus memutuskan dulu apakah "
        "masing-masing stabil atau mengembara. Suku deterministik: case {c}, {ci}.",
        c=case,
        ce=case_en,
        ci=case_id,
    )
    return make_result(
        test="Bounds test (long-run link, Pesaran-Shin-Smith)",
        key="bounds_test",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=stat,
        p_value=p_upper,
        alpha=alpha,
        problem=problem,
        statistic_name="F",
        details={
            "case": case,
            "lower_bound": low,
            "upper_bound": high,
            "level": level,
            "p_value_lower": p_lower,
            "p_value_upper": p_upper,
            "critical_values": crit.to_dict(),
        },
        guide=guide_for("cointegration"),
    )


#: Trace test critical values (10%, 5%, 1%) with a constant restricted to the long-run link, by number of
#: series minus rank (Osterwald-Lenum, 1992, Table 1*), as used by R's urca::ca.jo(ecdet = "const").
_TRACE_CV_CONST = {
    1: (7.52, 9.24, 12.97),
    2: (17.85, 19.96, 24.60),
    3: (32.00, 34.91, 41.07),
    4: (49.65, 53.12, 60.16),
    5: (71.86, 76.07, 84.45),
    6: (97.18, 102.14, 111.01),
    7: (126.58, 131.70, 143.09),
    8: (159.48, 165.58, 177.20),
    9: (196.37, 202.92, 215.74),
    10: (236.54, 244.15, 257.68),
    11: (282.45, 291.40, 307.64),
}


def _trace_restricted_const(endog: np.ndarray, k_ar_diff: int) -> np.ndarray:
    """Johansen trace statistics for r = 0, 1, ..., k-1 with a constant inside the long-run link."""
    y = np.asarray(endog, dtype=float)
    dy = np.diff(y, axis=0)
    T = dy.shape[0] - k_ar_diff
    z0 = dy[k_ar_diff:]
    z1 = np.column_stack([y[k_ar_diff:-1], np.ones(T)])
    if k_ar_diff:
        z2 = np.column_stack([dy[k_ar_diff - i : -i] for i in range(1, k_ar_diff + 1)])
        r0 = z0 - z2 @ np.linalg.lstsq(z2, z0, rcond=None)[0]
        r1 = z1 - z2 @ np.linalg.lstsq(z2, z1, rcond=None)[0]
    else:
        r0, r1 = z0, z1
    s00, s01, s11 = r0.T @ r0 / T, r0.T @ r1 / T, r1.T @ r1 / T
    mat = np.linalg.solve(s11, s01.T @ np.linalg.solve(s00, s01))
    lam = np.sort(np.real(np.linalg.eigvals(mat)))[::-1][: y.shape[1]]
    lam = np.clip(lam, 0.0, 1 - 1e-12)
    return np.array([-T * np.sum(np.log(1 - lam[r:])) for r in range(y.shape[1])])


def _rank_from_trace(stats_: np.ndarray, crits: list[float]) -> int:
    for r, (st, cv) in enumerate(zip(stats_, crits, strict=True)):
        if st < cv:
            return r
    return len(stats_)


def coint_rank(model, alpha: float = 0.05) -> Result:
    """Does the number of long-run links in a VECM match what the data support?

    Runs the Johansen trace test on the model's data (with the same lags and
    deterministic terms) and compares its rank with the rank the model uses.

    Parameters
    ----------
    model : fitted statsmodels VECM results
    alpha : float, default 0.05 (0.01, 0.05 or 0.10)
    """
    from statsmodels.tsa.vector_ar.vecm import select_coint_rank

    alpha = check_alpha(alpha)
    signif = min((0.01, 0.05, 0.10), key=lambda a: abs(a - alpha))
    inner = model.model
    endog = np.asarray(inner.endog, dtype=float)
    k = endog.shape[1]
    det = str(getattr(inner, "deterministic", "n"))
    if det == "ci":
        if k > 11:
            raise ValueError("critical values are tabulated for up to 11 series.")
        stats_arr = _trace_restricted_const(endog, int(inner.k_ar_diff))
        col = {0.10: 0, 0.05: 1, 0.01: 2}[signif]
        crits = [_TRACE_CV_CONST[k - r][col] for r in range(k)]
        stats_ = [float(v) for v in stats_arr]
        found = _rank_from_trace(stats_arr, crits)
    elif det in ("n", "nc", "co"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sel = select_coint_rank(
                endog, -1 if det in ("n", "nc") else 0, int(inner.k_ar_diff), method="trace", signif=signif
            )
        found = int(sel.rank)
        stats_ = [float(v) for v in sel.test_stats]
        crits = [float(c) for c in sel.crit_vals]
    else:
        raise ValueError(
            f"the rank check supports deterministic='n', 'co' or 'ci'; this model uses {det!r}. Run "
            "pm.johansen() on the data with matching settings instead."
        )
    used = int(model.coint_rank)
    problem = found != used
    checks = M(
        "Whether the number of long-run links the model assumes ({u}) matches what the Johansen trace test "
        "finds in the data.",
        "Apakah jumlah hubungan jangka panjang yang dianggap model ({u}) sesuai dengan temuan uji trace Johansen "
        "pada data.",
        u=used,
    )
    if problem:
        verdict = M(
            "The trace test finds {f} long-run link(s) among the {k} series, but the model uses {u}.",
            "Uji trace menemukan {f} hubungan jangka panjang di antara {k} deret, tetapi model memakai {u}.",
            f=found,
            k=k,
            u=used,
        )
        meaning = M(
            "Too many links forces patterns that are not there; too few throws away long-run information.",
            "Terlalu banyak hubungan memaksakan pola yang tidak ada; terlalu sedikit membuang informasi jangka "
            "panjang.",
        )
        nxt = M(
            "Re-fit with coint_rank={f}. If the trace test finds 0, model the differences with a VAR; if it "
            "finds {k}, the series are steady and a VAR in levels fits.",
            "Estimasi ulang dengan coint_rank={f}. Jika uji trace menemukan 0, modelkan diferensinya dengan VAR; "
            "jika menemukan {k}, deret stabil dan VAR dalam level cocok.",
            f=found,
            k=k,
        )
    else:
        verdict = M(
            "The trace test also finds {f} long-run link(s) among the {k} series, as the model assumes.",
            "Uji trace juga menemukan {f} hubungan jangka panjang di antara {k} deret, sesuai anggapan model.",
            f=found,
            k=k,
        )
        meaning = M(
            "The model's number of long-run links is backed by the data.",
            "Jumlah hubungan jangka panjang dalam model didukung data.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Cointegration rank check (Johansen trace test)",
        key="coint_rank",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=stats_[0] if stats_ else None,
        p_value=None,
        alpha=signif,
        problem=problem,
        statistic_name="trace statistic (r = 0)",
        details={"rank_found": found, "rank_used": used, "trace_stats": stats_, "critical_values": crits},
        guide=guide_for("cointegration"),
    )


#: Persistence this close to 1 is treated as integrated GARCH (shocks never fade).
_IGARCH_TOL = 1e-3


def _garch_parts(res) -> dict[str, Any]:
    """Persistence, half-life and long-run volatility of an arch volatility model."""
    params = res.params
    vol = res.model.volatility
    vname = type(vol).__name__
    alphas = [float(params[n]) for n in params.index if n.startswith("alpha[")]
    gammas = [float(params[n]) for n in params.index if n.startswith("gamma[")]
    betas = [float(params[n]) for n in params.index if n.startswith("beta[")]
    omega = float(params["omega"]) if "omega" in params.index else float("nan")
    power = float(getattr(vol, "power", 2.0))
    if vname == "EGARCH":
        persistence = sum(betas)
    elif vname in ("GARCH",) and power == 2.0:
        persistence = sum(alphas) + 0.5 * sum(gammas) + sum(betas)
    elif vname == "GARCH":
        # TARCH/ZARCH (power 1): the same sum is the usual summary of persistence.
        persistence = sum(alphas) + 0.5 * sum(gammas) + sum(betas)
    else:
        persistence = float("nan")
    # Within 0.001 of 1 the half-life runs to hundreds of periods or more and the long-run level is not
    # pinned down, so it is read as integrated (IGARCH) rather than printing a meaningless number.
    integrated = persistence >= 1 - _IGARCH_TOL
    half = math.log(0.5) / math.log(persistence) if persistence > 0 and not integrated else float("inf")
    if vname == "GARCH" and power == 2.0 and not integrated:
        long_var = omega / (1 - persistence)
    else:
        long_var = float("nan")
    return {
        "vol": vname,
        "power": power,
        "alphas": alphas,
        "gammas": gammas,
        "betas": betas,
        "omega": omega,
        "persistence": persistence,
        "half_life": half,
        "long_run_variance": long_var,
        "integrated": integrated,
    }


def mcleod_li(model_or_series, lags: int | None = None, alpha: float = 0.05) -> Result:
    """McLeod and Li (1983) test: a Ljung-Box test on the squared (standardized) errors.

    After a GARCH model, it checks whether any volatility clustering is
    left that the model has not captured. Works on a fitted ``arch`` model
    (its standardized residuals), any model with ``.resid``, or a series.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    alpha = check_alpha(alpha)
    if hasattr(model_or_series, "std_resid"):
        x = _series(model_or_series.std_resid)
    elif hasattr(model_or_series, "resid"):
        x = _series(model_or_series.resid)
    else:
        x = _series(model_or_series)
    if x.size < 20:
        raise ValueError(f"the McLeod-Li test needs at least 20 values; got {x.size}.")
    lags = default_lags(x.size) if lags is None else int(lags)
    if lags < 1:
        raise ValueError("lags must be at least 1.")
    table = acorr_ljungbox(x**2, lags=[lags], return_df=True)
    q, p = float(table["lb_stat"].iloc[-1]), float(table["lb_pvalue"].iloc[-1])
    problem = p < alpha
    checks = M(
        "Whether large errors still come in clusters after the model, by testing the squared errors for links "
        "to earlier squared errors.",
        "Apakah galat besar masih datang berkelompok setelah model, dengan menguji apakah kuadrat galat terkait "
        "dengan kuadrat galat sebelumnya.",
    )
    if problem:
        verdict = M(
            "Volatility clustering is left over within {h} periods ({p}, below {a}).",
            "Masih ada sisa pengelompokan volatilitas dalam {h} periode ({p}, di bawah {a}).",
            h=lags,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The model has not caught all the ups and downs in risk, so its risk forecasts can be off.",
            "Model belum menangkap semua naik-turun risiko, jadi prediksi risikonya bisa meleset.",
        )
        nxt = M(
            "Add terms to the volatility model (for example p=2 or q=2), or try GJR or EGARCH, and compare BIC.",
            "Tambah suku pada model volatilitas (misalnya p=2 atau q=2), atau coba GJR atau EGARCH, lalu bandingkan "
            "BIC.",
        )
    else:
        verdict = M(
            "No clear sign of volatility clustering left over within {h} periods ({p}, not below {a}).",
            "Tidak ada tanda jelas sisa pengelompokan volatilitas dalam {h} periode ({p}, tidak di bawah {a}).",
            h=lags,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The model seems to have caught the ups and downs in risk.",
            "Model tampaknya sudah menangkap naik-turun risiko.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="McLeod-Li test (volatility clustering left over)",
        key="mcleod_li",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=q,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="Q",
        details={"lags": lags, "nobs": int(x.size)},
    )


def garch_persistence(model) -> Result:
    """How long do shocks to volatility last in a fitted GARCH-type model?

    Persistence is alpha + gamma/2 + beta for GARCH and GJR (with a symmetric
    error distribution), and the sum of beta for EGARCH. Below 1 the
    variance settles to a long-run level; the half-life is how many periods
    it takes for half of a shock to fade: ln(0.5) / ln(persistence).

    Parameters
    ----------
    model : fitted ``arch`` model result (``arch_model(...).fit()``)
    """
    if kind_of(model) != "garch":
        raise TypeError(
            "garch_persistence() needs a fitted model from the arch package: arch_model(y).fit()."
        )
    g = _garch_parts(model)
    pers = g["persistence"]
    if not np.isfinite(pers):
        raise ValueError(f"persistence is not defined for a {g['vol']} volatility model.")
    half = g["half_life"]
    checks = M(
        "How long a burst of volatility lasts. Persistence close to 1 means wild periods fade slowly; at or "
        "above 1 they never fade.",
        "Berapa lama lonjakan volatilitas bertahan. Persistensi mendekati 1 berarti periode bergejolak memudar "
        "perlahan; sama dengan atau di atas 1 berarti tidak pernah memudar.",
    )
    if g["integrated"]:
        problem: bool | None = True
        verdict = M(
            "Volatility does not settle: persistence is {p}, at or within 0.001 of 1.",
            "Volatilitas tidak stabil: persistensi {pi}, sama dengan atau dalam jarak 0,001 dari 1.",
            p=num(pers, 4),
            pi=num_id(pers, 4),
        )
        meaning = M(
            "Shocks to the risk never die out, so there is no long-run level of volatility and long-horizon "
            "risk forecasts keep growing. This is called integrated GARCH (IGARCH).",
            "Guncangan pada risiko tidak pernah hilang, jadi tidak ada tingkat volatilitas jangka panjang dan "
            "prediksi risiko jangka panjang terus membesar. Ini disebut GARCH terintegrasi (IGARCH).",
        )
        nxt = M(
            "Look for breaks (a crisis can push persistence up), try a t distribution (dist='t'), a GJR or "
            "EGARCH model, or a shorter sample.",
            "Cari patahan (krisis bisa menaikkan persistensi), coba distribusi t (dist='t'), model GJR atau "
            "EGARCH, atau sampel yang lebih pendek.",
        )
    else:
        problem = None if pers > 0.98 else False
        verdict = M(
            "Volatility settles: persistence is {p}, so half of a shock to the risk fades in about {h} periods.",
            "Volatilitas stabil: persistensi {pi}, jadi separuh guncangan pada risiko memudar dalam sekitar {hi} "
            "periode.",
            p=num(pers),
            pi=num_id(pers),
            h=num(half, 1),
            hi=num_id(half, 1),
        )
        meaning = M(
            "Wild periods do calm down."
            + (
                " With persistence this close to 1 they calm down slowly, so check the result on part of the sample."
                if problem is None
                else " The model has a long-run level of volatility to return to."
            ),
            "Periode bergejolak memang mereda."
            + (
                " Dengan persistensi sedekat ini dengan 1, redanya lambat, jadi periksa hasilnya pada sebagian "
                "sampel."
                if problem is None
                else " Model punya tingkat volatilitas jangka panjang untuk dituju."
            ),
        )
        nxt = M(
            "No change needed for this issue."
            if problem is False
            else "Re-fit on the first and second half of the data and compare the persistence.",
            "Tidak perlu perubahan untuk masalah ini."
            if problem is False
            else "Estimasi ulang pada paruh pertama dan kedua data, lalu bandingkan persistensinya.",
        )
    return make_result(
        test="Volatility persistence check (GARCH)",
        key="garch_persistence",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=pers,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="persistence",
        details=dict(g),
    )


def sign_bias(model, alpha: float = 0.05) -> Result:
    """Engle and Ng (1993) sign bias test on a fitted GARCH-type model.

    Regresses the squared standardized residuals on a dummy for bad news,
    and on bad and good news times last period's residual. The joint F test
    asks whether good and bad news change the risk differently from what the
    model already allows.

    Parameters
    ----------
    model : fitted ``arch`` model result, or an array of standardized residuals
    alpha : float, default 0.05
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    z = _series(model.std_resid) if hasattr(model, "std_resid") else _series(model)
    if z.size < 30:
        raise ValueError(f"the sign bias test needs at least 30 values; got {z.size}.")
    lag = z[:-1]
    s_neg = (lag < 0).astype(float)
    s_pos = 1.0 - s_neg
    X = sm.add_constant(np.column_stack([s_neg, s_neg * lag, s_pos * lag]))
    fit = sm.OLS(z[1:] ** 2, X).fit()
    ft = fit.f_test(np.eye(4)[1:])
    f = float(np.asarray(ft.fvalue).ravel()[0])
    p = float(ft.pvalue)
    t_sign = float(fit.tvalues[1])
    problem = p < alpha
    checks = M(
        "Whether bad news (a negative surprise) and good news of the same size change the risk differently "
        "from what the volatility model assumes.",
        "Apakah kabar buruk (kejutan negatif) dan kabar baik berukuran sama mengubah risiko secara berbeda "
        "dari yang dianggap model volatilitas.",
    )
    if problem:
        verdict = M(
            "Good and bad news move the risk in a way the model misses ({p}, below {a}).",
            "Kabar baik dan buruk menggerakkan risiko dengan cara yang terlewat oleh model ({p}, di bawah {a}).",
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Often bad news raises risk more than good news does (the leverage effect). A symmetric GARCH cannot "
            "capture that, so its risk forecasts are off after large moves.",
            "Sering kabar buruk menaikkan risiko lebih dari kabar baik (efek leverage). GARCH simetris tidak "
            "bisa menangkapnya, jadi prediksi risikonya meleset setelah gerakan besar.",
        )
        nxt = M(
            "Fit an asymmetric model: GJR-GARCH with arch_model(y, p=1, o=1, q=1), or EGARCH with "
            "arch_model(y, vol='EGARCH', p=1, o=1, q=1), and compare BIC.",
            "Estimasi model asimetris: GJR-GARCH dengan arch_model(y, p=1, o=1, q=1), atau EGARCH dengan "
            "arch_model(y, vol='EGARCH', p=1, o=1, q=1), lalu bandingkan BIC.",
        )
    else:
        verdict = M(
            "No clear sign that good and bad news move the risk differently from what the model allows ({p}, not "
            "below {a}).",
            "Tidak ada tanda jelas bahwa kabar baik dan buruk menggerakkan risiko secara berbeda dari yang "
            "dimungkinkan model ({p}, tidak di bawah {a}).",
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The model's treatment of good and bad news fits the data.",
            "Cara model memperlakukan kabar baik dan buruk sesuai dengan data.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Engle-Ng sign bias test (do good and bad news move risk differently?)",
        key="sign_bias",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=f,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="F",
        details={
            "sign_bias_t": t_sign,
            "negative_size_bias_t": float(fit.tvalues[2]),
            "positive_size_bias_t": float(fit.tvalues[3]),
            "t_p_values": [float(x) for x in fit.pvalues[1:]],
        },
    )


def regime_clarity(model) -> Result:
    """Regime classification measure (RCM) of Ang and Bekaert (2002) for a Markov switching model.

    RCM = 100 * K^2 / (K - 1)^2 * mean over periods of prod_k p_k, where p_k are
    the smoothed regime probabilities (K regimes); for two regimes it is
    400 * mean(p * (1 - p)). 0 means every period clearly belongs to one
    regime; 100 means the model cannot tell them apart.
    """
    if kind_of(model) != "markov":
        raise TypeError("regime_clarity() needs a fitted MarkovRegression or MarkovAutoregression result.")
    probs = np.asarray(model.smoothed_marginal_probabilities, dtype=float)
    if probs.ndim == 1:
        probs = probs[:, None]
    k = probs.shape[1]
    if k < 2:
        raise ValueError("the model has only one regime.")
    rcm = (
        float(100 * k**2 / (k - 1) ** 2 * np.mean(np.prod(probs, axis=1)))
        if k == 2
        else float(100 * k**2 / (k - 1) ** 2 * np.mean(np.prod(probs, axis=1)) * k ** (k - 2))
    )
    rcm = min(max(rcm, 0.0), 100.0)
    share_clear = float(np.mean(probs.max(axis=1) > 0.9))
    problem: bool | None = rcm >= 50
    checks = M(
        "How sure the model is, period by period, about which regime the data were in.",
        "Seberapa yakin model, periode demi periode, tentang rezim mana yang sedang berlaku.",
    )
    if problem:
        verdict = M(
            "The regimes are not clearly separated (RCM = {r}; only {s} of periods are assigned with more than "
            "90% probability).",
            "Rezim tidak terpisah dengan jelas (RCM = {ri}; hanya {si} periode yang ditetapkan dengan peluang "
            "di atas 90%).",
            r=num(rcm, 1),
            ri=num_id(rcm, 1),
            s=f"{num(100 * share_clear, 0)}%",
            si=f"{num_id(100 * share_clear, 0)}%",
        )
        meaning = M(
            "The model often cannot tell which regime a period belongs to, so the regimes may not be real "
            "features of the data.",
            "Model sering tidak bisa membedakan rezim suatu periode, jadi rezim-rezim itu mungkin bukan ciri "
            "nyata data.",
        )
        nxt = M(
            "Compare with a model without switching (AIC, BIC), try fewer regimes, or let only the mean switch "
            "(switching_variance=False).",
            "Bandingkan dengan model tanpa perpindahan rezim (AIC, BIC), coba lebih sedikit rezim, atau biarkan "
            "hanya rata-rata yang berpindah (switching_variance=False).",
        )
    else:
        verdict = M(
            "The regimes are clearly separated (RCM = {r}; {s} of periods are assigned with more than 90% "
            "probability).",
            "Rezim terpisah dengan jelas (RCM = {ri}; {si} periode ditetapkan dengan peluang di atas 90%).",
            r=num(rcm, 1),
            ri=num_id(rcm, 1),
            s=f"{num(100 * share_clear, 0)}%",
            si=f"{num_id(100 * share_clear, 0)}%",
        )
        meaning = M(
            "For most periods the model is sure which regime the data were in.",
            "Untuk sebagian besar periode, model yakin rezim mana yang berlaku.",
        )
        nxt = M(
            "Plot model.smoothed_marginal_probabilities to see when each regime held, and check that the dates "
            "make sense (for example, known recessions).",
            "Buat plot model.smoothed_marginal_probabilities untuk melihat kapan tiap rezim berlaku, dan pastikan "
            "tanggalnya masuk akal (misalnya resesi yang diketahui).",
        )
    return make_result(
        test="Regime classification measure (how clearly the regimes separate)",
        key="regime_clarity",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=rcm,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="RCM",
        details={"share_clear": share_clear, "regimes": k},
    )


def var_granger(model, effect: str, cause: str, alpha: float = 0.05) -> Result:
    """Granger causality inside a fitted VAR: do past values of ``cause`` help predict ``effect``?

    Uses the F test of statsmodels' ``test_causality`` (Lutkepohl, 2005,
    Sec. 3.6.1), the same test as R's ``vars::causality``. "Helps predict"
    is about timing, not cause and effect, so the result never counts as a
    problem.
    """
    alpha = check_alpha(alpha)
    names = [str(n) for n in model.names]
    for v in (effect, cause):
        if v not in names:
            raise ValueError(f"{v!r} is not a series in this VAR. It has: {', '.join(names)}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = model.test_causality(effect, [cause], kind="f", signif=alpha)
    f, p = float(t.test_statistic), float(t.pvalue)
    helps = p < alpha
    checks = M(
        "Whether the past of {c} helps predict {e}, beyond what the past of all the other series already tells.",
        "Apakah masa lalu {c} membantu memprediksi {e}, melebihi yang sudah diberikan masa lalu semua deret lain.",
        c=cause,
        e=effect,
    )
    if helps:
        verdict = M(
            "Past values of {c} help predict {e} ({p}, below {a}). In the jargon, {c} Granger-causes {e}.",
            "Nilai masa lalu {c} membantu memprediksi {e} ({p}, di bawah {a}). Dalam istilah teknis, {c} "
            "Granger-cause {e}.",
            c=cause,
            e=effect,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "{c} tends to move first and {e} follows. That is timing, not proof of cause: a third factor could "
            "drive both.",
            "{c} cenderung bergerak lebih dulu dan {e} mengikuti. Itu soal urutan waktu, bukan bukti sebab: faktor "
            "ketiga bisa menggerakkan keduanya.",
            c=cause,
            e=effect,
        )
        nxt = M(
            "Look at the impulse response of {e} to a shock in {c} to see how big and how lasting the link is.",
            "Lihat respons impuls {e} terhadap guncangan pada {c} untuk melihat seberapa besar dan lama hubungannya.",
            c=cause,
            e=effect,
        )
    else:
        verdict = M(
            "No clear sign that past values of {c} help predict {e} ({p}, not below {a}).",
            "Tidak ada tanda jelas bahwa nilai masa lalu {c} membantu memprediksi {e} ({p}, tidak di bawah {a}).",
            c=cause,
            e=effect,
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Once the other series are known, the history of {c} adds little to forecasts of {e}.",
            "Setelah deret lain diketahui, sejarah {c} menambah sedikit untuk memprediksi {e}.",
            c=cause,
            e=effect,
        )
        nxt = M(
            "Check that the VAR is stable and its errors are without pattern; a wandering series can hide or fake "
            "this link.",
            "Pastikan VAR stabil dan galatnya tidak berpola; deret yang mengembara bisa menyembunyikan atau "
            "memalsukan hubungan ini.",
        )
    return make_result(
        test="Granger causality in the VAR (who helps predict whom)",
        key="var_granger",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=f,
        p_value=p,
        alpha=alpha,
        problem=False,
        statistic_name="F",
        details={"cause": cause, "effect": effect, "df": tuple(int(x) for x in t.df), "helps_predict": helps},
        guide=guide_for("cointegration"),
    )


# ---------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------


def _named(model, values) -> pd.Series:
    """Parameters (or p-values) as a Series named like the model's parameters."""
    if isinstance(values, pd.Series):
        return values
    names = getattr(model.model, "param_names", None) or [f"x{i}" for i in range(np.size(values))]
    return pd.Series(np.asarray(values, dtype=float).ravel(), index=list(names))


def _ci_named(uecm, values) -> pd.Series:
    """Long-run (UECM) values named like the level terms, also when the model was fitted on arrays."""
    if isinstance(values, pd.Series):
        return values
    names = [n[:-3] if n.endswith(".L1") else n for n in uecm.model.exog_names if not n.startswith("D.")]
    values = np.asarray(values, dtype=float).ravel()
    if len(names) != values.size:
        raise ValueError("the long-run terms could not be matched to their names")
    return pd.Series(values, index=names)


def _frame(model, values) -> pd.DataFrame:
    """VAR coefficients (or p-values, standard errors) as a table named like the model's terms."""
    if isinstance(values, pd.DataFrame):
        return values
    return pd.DataFrame(
        np.asarray(values, dtype=float), index=list(model.exog_names), columns=list(model.names)
    )


def _ci(model, alpha):
    try:
        ci = model.conf_int(alpha=alpha)
    except TypeError:
        ci = model.conf_int()
    ci = pd.DataFrame(np.asarray(ci, dtype=float), index=_named(model, model.params).index)
    return ci.iloc[:, 0], ci.iloc[:, 1]


def _dir(b: float) -> tuple[str, str]:
    return ("higher", "lebih tinggi") if b >= 0 else ("lower", "lebih rendah")


def _period(k: int) -> tuple[str, str]:
    return ("1 period" if k == 1 else f"{k} periods"), f"{k} periode"


def _title(model) -> str:
    nobs = getattr(model, "nobs", None)
    try:
        n = int(nobs) if nobs is not None else None
    except (TypeError, ValueError):
        n = None
    return "Checks for this model" + (f" (n = {n})" if n else "")


def _ljung(results, notes, x, lags, alpha, model_df=0):
    from .autocorrelation import ljung_box

    lags = int(lags)
    if model_df >= lags:
        lags = model_df + max(2, lags // 2)
    run(results, notes, "Ljung-Box", ljung_box, Residuals(x), lags=lags, alpha=alpha, model_df=model_df)


def _arima_label(model) -> str:
    inner = model.model
    order = getattr(inner, "order", None) or (inner.k_ar if hasattr(inner, "k_ar") else 0, 0, 0)
    sorder = getattr(inner, "seasonal_order", (0, 0, 0, 0))
    k_exog = int(getattr(inner, "k_exog", 0) or 0)
    p, d, q = order
    P, D, Q, s = sorder
    base = f"ARIMA({p},{d},{q})"
    if s and (P or D or Q):
        base = f"SARIMA({p},{d},{q})({P},{D},{Q}){s}"
    if k_exog:
        base += " with predictors (ARIMAX)"
    return base


def explain_arima(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a statsmodels ARIMA or SARIMAX fit."""
    skipped: list[str] = []
    inner = model.model
    order = getattr(inner, "order", (0, 0, 0))
    sorder = getattr(inner, "seasonal_order", (0, 0, 0, 0))
    p, d, q = (int(v) for v in order)
    P, D, Q, s = (int(v) for v in sorder)
    y = str(getattr(inner, "endog_names", "y") or "y")
    params, pvals = _named(model, model.params), _named(model, model.pvalues)
    low, high = _ci(model, alpha)
    on = ("the series", "deret ini")
    if d or D:
        on = ("the changes in the series", "perubahan deret ini")
    coefs = []
    exog_names = list(getattr(inner, "exog_names", None) or [])
    is_arima_cls = type(inner).__name__ == "ARIMA"
    for name in params.index:
        b = float(params[name])
        lo, hi, pv = low[name], high[name], pvals[name]
        ci = ci_msg(lo, hi, alpha)
        n = str(name)
        if n == "sigma2" or n.startswith("sigma2"):
            continue
        if n.startswith("ar.S.L") or n.startswith("ma.S.L"):
            lag = int(n.split("L")[-1])
            seasons = lag // s if s else lag
            when = (
                f"{seasons} season ago ({lag} periods)"
                if seasons == 1
                else f"{seasons} seasons ago ({lag} periods)",
                f"{seasons} musim lalu ({lag} periode)",
            )
            if n.startswith("ar."):
                sent = M(
                    "{n}: each value of {o} carries over {b} of its value from {w}, for example the same month "
                    "last year{c}.",
                    "{n}: setiap nilai {oi} membawa {bi} dari nilainya pada {wi}, misalnya bulan yang sama tahun "
                    "lalu{c}.",
                    n=n,
                    o=on[0],
                    oi=on[1],
                    b=num(b),
                    bi=num_id(b),
                    w=when[0],
                    wi=when[1],
                    c=ci,
                )
            else:
                sent = M(
                    "{n}: {b} of the surprise from {w} carries into this period's value of {o}{c}.",
                    "{n}: {bi} dari kejutan pada {wi} terbawa ke nilai {oi} periode ini{c}.",
                    n=n,
                    o=on[0],
                    oi=on[1],
                    b=num(b),
                    bi=num_id(b),
                    w=when[0],
                    wi=when[1],
                    c=ci,
                )
        elif n.startswith("ar.L"):
            lag = int(n.split("L")[-1])
            per = _period(lag)
            tail_en = (
                " Values above the usual level tend to stay above it."
                if b > 0
                else " A value above the usual level tends to be followed by one below it."
            )
            tail_id = (
                " Nilai di atas tingkat biasa cenderung tetap di atas."
                if b > 0
                else " Nilai di atas tingkat biasa cenderung diikuti nilai di bawahnya."
            )
            sent = M(
                "{n}: each value of {o} carries over {b} of the value {w} earlier, measured from its usual "
                "level{c}.{t}",
                "{n}: setiap nilai {oi} membawa {bi} dari nilai {wi} sebelumnya, diukur dari tingkat biasanya{c}.{ti}",
                n=n,
                o=on[0],
                oi=on[1],
                b=num(b),
                bi=num_id(b),
                w=per[0],
                wi=per[1],
                c=ci,
                t=tail_en,
                ti=tail_id,
            )
        elif n.startswith("ma.L"):
            lag = int(n.split("L")[-1])
            per = _period(lag)
            sent = M(
                "{n}: {b} of the surprise (the part nobody could forecast) from {w} ago carries into this "
                "period's value of {o}{c}.",
                "{n}: {bi} dari kejutan (bagian yang tidak bisa diprediksi) {wi} lalu terbawa ke nilai {oi} "
                "periode ini{c}.",
                n=n,
                o=on[0],
                oi=on[1],
                b=num(b),
                bi=num_id(b),
                w=per[0],
                wi=per[1],
                c=ci,
            )
        elif n in ("const", "intercept"):
            if is_arima_cls and n == "const":
                sent = M(
                    "{n}: the long-run average of {o} is {b}{c}.",
                    "{n}: rata-rata jangka panjang {oi} adalah {bi}{c}.",
                    n=n,
                    o=on[0],
                    oi=on[1],
                    b=num(b),
                    bi=num_id(b),
                    c=ci,
                )
            else:
                sent = M(
                    "{n}: a constant added each period ({b}){c}. With AR terms, the long-run average is this "
                    "constant divided by (1 minus the sum of the AR coefficients).",
                    "{n}: konstanta yang ditambahkan setiap periode ({bi}){c}. Dengan suku AR, rata-rata jangka "
                    "panjang adalah konstanta ini dibagi (1 dikurangi jumlah koefisien AR).",
                    n=n,
                    b=num(b),
                    bi=num_id(b),
                    c=ci,
                )
        elif n in ("drift", "trend", "x1") and n not in exog_names:
            sent = M(
                "{n}: a steady trend: {o} grows by about {b} each period{c}.",
                "{n}: tren yang stabil: {oi} bertambah sekitar {bi} setiap periode{c}.",
                n=n,
                o=on[0],
                oi=on[1],
                b=num(b),
                bi=num_id(b),
                c=ci,
            )
        else:
            dr = _dir(b)
            sent = M(
                "{n}: each one-unit increase goes with {o} {b} {d} in the same period, on top of the pattern over "
                "time{c}.",
                "{n}: setiap kenaikan satu unit sejalan dengan {oi} {bi} {di} pada periode yang sama, di luar pola "
                "dari waktu ke waktu{c}.",
                n=n,
                o=on[0],
                oi=on[1],
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=dr[0],
                di=dr[1],
                c=ci,
            )
        coefs.append(coef(n, b, lo, hi, pv, alpha, sent))
    label = _arima_label(model)
    about = M(
        "An ARIMA model forecasts a series from its own past: AR terms use past values, MA terms use past "
        "surprises, and I (differencing, d = {d}) works on the changes instead of the levels when the series "
        "wanders."
        + (
            " The seasonal part does the same with values one or more seasons back ({s} periods per season)."
            if s and (P or D or Q)
            else ""
        ),
        "Model ARIMA memprediksi deret dari masa lalunya sendiri: suku AR memakai nilai masa lalu, suku MA "
        "memakai kejutan masa lalu, dan I (differencing, d = {d}) bekerja pada perubahan, bukan level, bila "
        "deret mengembara."
        + (
            " Bagian musiman melakukan hal yang sama dengan nilai satu musim atau lebih sebelumnya ({s} periode per "
            "musim)."
            if s and (P or D or Q)
            else ""
        ),
        d=d,
        s=s,
    )
    reading = M(
        "AR and MA coefficients describe how the series moves over time, not cause and effect. Judge an ARIMA "
        "model mainly by its forecasts and by whether its errors are left without pattern (the checks below).",
        "Koefisien AR dan MA menggambarkan gerak deret dari waktu ke waktu, bukan sebab-akibat. Nilai model "
        "ARIMA terutama dari prediksinya dan dari apakah galatnya tidak lagi berpola (pemeriksaan di bawah).",
    )
    sigma2 = finite(params.get("sigma2", getattr(model, "sigma2", None)))
    fit = []
    if sigma2 is not None and sigma2 > 0:
        fit.append(
            M(
                "A typical surprise (one standard deviation of the noise) is about {s} in the units of {y}.",
                "Kejutan yang umum (satu simpangan baku derau) sekitar {si} dalam satuan {y}.",
                s=num(math.sqrt(sigma2)),
                si=num_id(math.sqrt(sigma2)),
                y=y,
            )
        )
    fit.append(
        M(
            "AIC = {a}, BIC = {b}, log-likelihood = {l}. Lower AIC or BIC is better, but only compare models fitted "
            "to the same data with the same differencing.",
            "AIC = {ai}, BIC = {bi}, log-likelihood = {li}. AIC atau BIC yang lebih rendah lebih baik, tetapi "
            "bandingkan hanya model yang diestimasi pada data yang sama dengan differencing yang sama.",
            a=num(model.aic),
            b=num(model.bic),
            l=num(model.llf),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
            li=num_id(model.llf),
        )
    )
    sections = []
    if not int(getattr(inner, "k_exog", 0) or 0):
        h = s if s and s > 1 else 5
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = model.get_forecast(h)
                mean = np.asarray(fc.predicted_mean, dtype=float)
                bands = np.asarray(fc.conf_int(alpha=alpha), dtype=float)
            items = []
            level = int(round((1 - alpha) * 100))
            for i in range(h):
                items.append(
                    M(
                        "{i} step(s) ahead: {m} ({lv}% forecast interval {a} to {b}).",
                        "{i} langkah ke depan: {mi} (selang prediksi {lv}%: {ai} sampai {bi}).",
                        i=i + 1,
                        m=num(mean[i]),
                        mi=num_id(mean[i]),
                        lv=level,
                        a=num(bands[i, 0]),
                        b=num(bands[i, 1]),
                        ai=num_id(bands[i, 0]),
                        bi=num_id(bands[i, 1]),
                    )
                )
            items.append(
                M(
                    "Intervals widen with the horizon because uncertainty adds up. Use model.get_forecast(h) for more.",
                    "Selang melebar seiring jarak karena ketidakpastian bertambah. Gunakan model.get_forecast(h) "
                    "untuk lebih banyak.",
                )
            )
            sections.append((M("Forecasts", "Prediksi"), items))
        except Exception as err:  # noqa: BLE001 - extras never break the reading
            skipped.append(f"Forecasts could not be computed ({type(err).__name__}).")
    results: list[Result] = []
    notes: list[str] = list(skipped)
    if checks:
        resid = np.asarray(model.resid, dtype=float)
        burn = int(getattr(model, "loglikelihood_burn", 0) or 0)
        resid = resid[burn:]
        resid = resid[np.isfinite(resid)]
        model_df = p + q + P + Q
        _ljung(results, notes, resid, default_lags(resid.size, s if (P or D or Q) else 0), alpha, model_df)
        from .normality import jarque_bera

        run(results, notes, "Jarque-Bera", jarque_bera, Residuals(resid), alpha=alpha)
        run(results, notes, "ARCH LM", arch_lm, Residuals(resid), alpha=alpha)
        run(results, notes, "Stability check", stability, model)
        if burn:
            notes.append(
                f"The first {burn} residual(s) were left out of the checks: they come from the start-up of the "
                "differencing and say nothing about the model."
            )
    return report(
        model=M(label, label.replace("with predictors", "dengan prediktor")),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


def _var_r2(model) -> dict[str, float]:
    resid = np.asarray(model.resid, dtype=float)
    y = np.asarray(model.endog, dtype=float)[model.k_ar :]
    out = {}
    for j, name in enumerate(model.names):
        sst = float(np.sum((y[:, j] - y[:, j].mean()) ** 2))
        out[str(name)] = 1 - float(np.sum(resid[:, j] ** 2)) / sst if sst > 0 else float("nan")
    return out


def explain_var(model, alpha: float = 0.05, checks: bool = True, horizon: int = 10) -> ModelReport:
    """Plain-language reading of a statsmodels VAR fit, with Granger causality, impulse responses and FEVD."""
    skipped: list[str] = []
    names = [str(n) for n in model.names]
    k, p = len(names), int(model.k_ar)
    params, pvals, se = (_frame(model, v) for v in (model.params, model.pvalues, model.stderr))
    z = stats.norm.ppf(1 - alpha / 2)
    coefs = []
    for eq in names:
        for term in params.index:
            t = str(term)
            if t in ("const", "trend") or not t.startswith("L"):
                continue
            lag_s, _, var = t.partition(".")
            lag = int(lag_s[1:])
            b = float(params.loc[term, eq])
            s = float(se.loc[term, eq])
            dr = _dir(b)
            per = _period(lag)
            own = var == eq
            if own:
                what_en, what_id = (
                    f"a one-unit higher value of {eq} itself",
                    f"nilai {eq} sendiri yang satu unit lebih tinggi",
                )
            else:
                what_en, what_id = f"a one-unit higher {var}", f"{var} yang satu unit lebih tinggi"
            sent = M(
                "{eq}: {w} {pe} earlier goes with {eq} {b} {d} now, holding the other past values fixed{c}.",
                "{eq}: {wi} {pei} sebelumnya sejalan dengan {eq} {bi} {di} sekarang, dengan nilai masa lalu "
                "lainnya tetap{c}.",
                eq=eq,
                w=what_en,
                wi=what_id,
                pe=per[0],
                pei=per[1],
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=dr[0],
                di=dr[1],
                c=ci_msg(b - z * s, b + z * s, alpha),
            )
            coefs.append(coef(f"{eq}: {t}", b, b - z * s, b + z * s, float(pvals.loc[term, eq]), alpha, sent))
    about = M(
        "A vector autoregression (VAR) with {p} lag(s) models {k} series together: each one is explained by the "
        "past values of all of them. It shows how the series feed into each other over time, without deciding in "
        "advance which one drives which.",
        "Vector autoregression (VAR) dengan {p} lag memodelkan {k} deret bersama: setiap deret dijelaskan oleh "
        "nilai masa lalu semua deret. Model ini menunjukkan bagaimana deret saling memengaruhi dari waktu ke "
        "waktu, tanpa menentukan lebih dulu siapa menggerakkan siapa.",
        p=p,
        k=k,
    )
    reading = M(
        "Single VAR coefficients are hard to read because each series appears several times. The Granger tests, "
        "impulse responses and variance shares below sum them up. These show timing and prediction, not cause "
        "and effect.",
        "Koefisien VAR satu per satu sulit dibaca karena setiap deret muncul beberapa kali. Uji Granger, respons "
        "impuls dan porsi varians di bawah merangkumnya. Semua itu menunjukkan urutan waktu dan prediksi, bukan "
        "sebab-akibat.",
    )
    fit = []
    for name, r2 in _var_r2(model).items():
        if np.isfinite(r2):
            fit.append(
                M(
                    "The past values explain {r}% of the variation in {n}.",
                    "Nilai masa lalu menjelaskan {ri}% variasi pada {n}.",
                    r=num(100 * r2, 0),
                    ri=num_id(100 * r2, 0),
                    n=name,
                )
            )
    fit.append(
        M(
            "AIC = {a}, BIC = {b}, HQIC = {h}. Lower is better when comparing lag lengths on the same data.",
            "AIC = {ai}, BIC = {bi}, HQIC = {hi}. Lebih rendah lebih baik saat membandingkan panjang lag pada data "
            "yang sama.",
            a=num(model.aic),
            b=num(model.bic),
            h=num(model.hqic),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
            hi=num_id(model.hqic),
        )
    )
    sections = []
    # Granger causality, every ordered pair, as results (an answer about timing, not a problem)
    granger_results: list[Result] = []
    for cause in names:
        for effect in names:
            if cause != effect:
                granger_results.append(var_granger(model, effect, cause, alpha=alpha))
    # Impulse responses (orthogonalised, Cholesky order of the columns) and FEVD
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            irf = model.irf(horizon)
            orth = np.asarray(irf.orth_irfs)  # (h+1, k, k): [t, response, impulse]
            cov = np.asarray(irf.cov(orth=True))
            se_irf = np.sqrt(np.maximum(np.array([np.diag(c) for c in cov]), 0)).reshape(
                orth.shape[0], k, k, order="F"
            )
            fevd = model.fevd(horizon).decomp  # (k, h, k): [response, t, shock]
        irf_items = []
        for j, imp in enumerate(names):
            for i, resp in enumerate(names):
                path = orth[:, i, j]
                t_peak = int(np.argmax(np.abs(path)))
                peak = float(path[t_peak])
                band = float(se_irf[t_peak, i, j]) * stats.norm.ppf(1 - alpha / 2)
                sure = abs(peak) > band
                when = (
                    ("in the same period", "pada periode yang sama")
                    if t_peak == 0
                    else (f"{t_peak} period(s) later", f"{t_peak} periode kemudian")
                )
                irf_items.append(
                    M(
                        "A typical shock to {a} moves {b} most {t}, by {v}{s}.",
                        "Guncangan biasa pada {a} paling menggerakkan {b} {ti}, sebesar {vi}{si}.",
                        a=imp,
                        b=resp,
                        t=when[0],
                        ti=when[1],
                        v=num(peak),
                        vi=num_id(peak),
                        s=" (clearly not zero)" if sure else " (not clearly different from zero)",
                        si=" (jelas bukan nol)" if sure else " (belum jelas berbeda dari nol)",
                    )
                )
        irf_items.append(
            M(
                "Shocks are separated in the column order ({o}), so a shock to an earlier series can move later ones "
                "in the same period but not the other way round. Reorder the columns to check that the story holds.",
                "Guncangan dipisahkan menurut urutan kolom ({o}), jadi guncangan pada deret yang lebih awal bisa "
                "menggerakkan deret berikutnya pada periode yang sama, tetapi tidak sebaliknya. Ubah urutan kolom "
                "untuk memeriksa apakah ceritanya tetap.",
                o=", ".join(names),
            )
        )
        sections.append((M("Impulse responses", "Respons impuls"), irf_items))
        fevd_items = []
        for i, resp in enumerate(names):
            shares = fevd[i, -1, :]
            parts_en = ", ".join(f"{names[j]} {num(100 * shares[j], 0)}%" for j in range(k))
            parts_id = ", ".join(f"{names[j]} {num_id(100 * shares[j], 0)}%" for j in range(k))
            fevd_items.append(
                M(
                    "Forecast errors for {r} {h} periods ahead come from shocks to: {pe}.",
                    "Galat prediksi {r} {h} periode ke depan berasal dari guncangan pada: {pi}.",
                    r=resp,
                    h=horizon,
                    pe=parts_en,
                    pi=parts_id,
                )
            )
        sections.append(
            (
                M(
                    "Where forecast errors come from (variance decomposition)",
                    "Asal galat prediksi (dekomposisi varians)",
                ),
                fevd_items,
            )
        )
    except Exception as err:  # noqa: BLE001 - extras never break the reading
        skipped.append(f"Impulse responses and variance shares could not be computed ({type(err).__name__}).")
    results: list[Result] = []
    notes: list[str] = list(skipped)
    if checks:
        run(results, notes, "Stability check", stability, model)
        run(results, notes, "Portmanteau", portmanteau, model, alpha=alpha)
        run(results, notes, "Multivariate Jarque-Bera", var_normality, model, alpha=alpha)
        for name, x in zip(names, np.asarray(model.resid, dtype=float).T, strict=False):
            run(results, notes, f"ARCH LM ({name})", arch_lm, Residuals(x), alpha=alpha, name=name)
            if results and results[-1].key == "arch_lm":
                results[-1].details["series"] = name
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                sel = model.model.select_order(max(p + 2, min(12, int(model.nobs) // (3 * k + 1))))
            picks = {c: int(v) for c, v in sel.selected_orders.items()}
            notes.append(
                f"Lag length: the model uses {p}. AIC would pick {picks.get('aic')}, BIC {picks.get('bic')} and "
                f"HQIC {picks.get('hqic')}. BIC tends to pick short models, AIC longer ones."
            )
        except Exception as err:  # noqa: BLE001 - extras never break the reading
            notes.append(f"Lag length comparison could not be computed ({type(err).__name__}).")
    results = granger_results + results
    return report(
        model=M(
            f"Vector autoregression (VAR) with {p} lag(s), {k} series",
            f"Vector autoregression (VAR) dengan {p} lag, {k} deret",
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


def explain_vecm(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a statsmodels VECM fit: long-run links, adjustment speeds and short run."""
    inner = model.model
    names = [str(n) for n in (inner.endog_names or [f"y{i + 1}" for i in range(model.neqs)])]
    r = int(model.coint_rank)
    beta = np.asarray(model.beta, dtype=float)
    alpha_m = np.asarray(model.alpha, dtype=float)
    z = stats.norm.ppf(1 - alpha / 2)
    det_coint = np.asarray(getattr(model, "det_coef_coint", np.zeros((0, r))), dtype=float)
    sections = []
    links = []
    for j in range(r):
        b = beta[:, j]
        lead = names[j]
        terms_en, terms_id = [], []
        for i, nm in enumerate(names):
            if i == j:
                continue
            c = -b[i] / b[j] if b[j] != 0 else float("nan")
            if abs(c) < 1e-12:
                continue
            sign = "+" if c >= 0 else "-"
            terms_en.append(f"{sign} {num(abs(c))} x {nm}")
            terms_id.append(f"{sign} {num_id(abs(c))} x {nm}")
        const_en = const_id = ""
        if det_coint.size and det_coint.shape[1] > j:
            for row in range(det_coint.shape[0]):
                c0 = -det_coint[row, j] / b[j]
                sign = "+" if c0 >= 0 else "-"
                lab = "constant" if row == 0 else "trend"
                lab_id = "konstanta" if row == 0 else "tren"
                const_en += f" {sign} {num(abs(c0))} ({lab})"
                const_id += f" {sign} {num_id(abs(c0))} ({lab_id})"
        eq_en = " ".join(terms_en).lstrip("+ ").strip()
        eq_id = " ".join(terms_id).lstrip("+ ").strip()
        links.append(
            M(
                "Long-run link {j}: {l} = {e}{c}. In the long run the series stay close to this line.",
                "Hubungan jangka panjang {j}: {l} = {ei}{ci}. Dalam jangka panjang deret-deret tetap dekat garis ini.",
                j=j + 1,
                l=lead,
                e=eq_en or "0",
                ei=eq_id or "0",
                c=const_en,
                ci=const_id,
            )
        )
    sections.append(
        (M("Long-run links (cointegrating relations)", "Hubungan jangka panjang (relasi kointegrasi)"), links)
    )
    coefs = []
    se_a = np.asarray(model.stderr_alpha, dtype=float)
    p_a = np.asarray(model.pvalues_alpha, dtype=float)
    for i, nm in enumerate(names):
        for j in range(r):
            a = float(alpha_m[i, j])
            s = float(se_a[i, j])
            moves_back = (a < 0) if i == j else None
            if i == j:
                extra_en = (
                    f" So {nm} closes about {num(100 * abs(a), 0)}% of a gap from the link each period."
                    if moves_back
                    else f" A positive value means {nm} moves away from the link, so the other series must do the "
                    "correcting."
                )
                extra_id = (
                    f" Jadi {nm} menutup sekitar {num_id(100 * abs(a), 0)}% selisih dari hubungan itu setiap periode."
                    if moves_back
                    else f" Nilai positif berarti {nm} menjauh dari hubungan itu, jadi deret lain yang harus "
                    "mengoreksi."
                )
            else:
                extra_en = extra_id = ""
            sent = M(
                "{n} adjustment to long-run link {j}: when the link is one unit out of balance ({l} above its "
                "long-run value), {n} changes by {a} next period{c}.{x}",
                "{n} penyesuaian terhadap hubungan jangka panjang {j}: saat hubungan itu tidak seimbang satu unit "
                "({l} di atas nilai jangka panjangnya), {n} berubah sebesar {ai} pada periode berikutnya{c}.{xi}",
                n=nm,
                j=j + 1,
                l=names[j],
                a=num(a),
                ai=num_id(a),
                c=ci_msg(a - z * s, a + z * s, alpha),
                x=extra_en,
                xi=extra_id,
            )
            coefs.append(
                coef(
                    f"{nm}: ec{j + 1}",
                    a,
                    a - z * s,
                    a + z * s,
                    p_a[i, j],
                    alpha,
                    sent,
                    effect=abs(a) if moves_back else None,
                    effect_name="share of the gap closed each period" if moves_back else "",
                )
            )
    gamma = np.asarray(model.gamma, dtype=float)
    se_g = np.asarray(model.stderr_gamma, dtype=float)
    p_g = np.asarray(model.pvalues_gamma, dtype=float)
    kd = int(model.k_ar - 1) if hasattr(model, "k_ar") else int(inner.k_ar_diff)
    for i, nm in enumerate(names):
        for lag in range(kd):
            for jj, src in enumerate(names):
                col = lag * len(names) + jj
                g = float(gamma[i, col])
                s = float(se_g[i, col])
                dr = _dir(g)
                per = _period(lag + 1)
                sent = M(
                    "{n}: a one-unit larger change in {s} {pe} earlier goes with a change in {n} {g} {d} now (short "
                    "run){c}.",
                    "{n}: perubahan {s} yang satu unit lebih besar {pei} sebelumnya sejalan dengan perubahan {n} "
                    "{gi} {di} sekarang (jangka pendek){c}.",
                    n=nm,
                    s=src,
                    pe=per[0],
                    pei=per[1],
                    g=num(abs(g)),
                    gi=num_id(abs(g)),
                    d=dr[0],
                    di=dr[1],
                    c=ci_msg(g - z * s, g + z * s, alpha),
                )
                coefs.append(
                    coef(f"{nm}: L{lag + 1}.d_{src}", g, g - z * s, g + z * s, p_g[i, col], alpha, sent)
                )
    about = M(
        "A vector error-correction model (VECM) is for series that wander but share {r} long-run link(s). It "
        "models the short-run changes and how fast each series moves back toward the long-run link after a "
        "shock.",
        "Vector error-correction model (VECM) dipakai untuk deret yang mengembara tetapi memiliki {r} hubungan "
        "jangka panjang. Model ini memodelkan perubahan jangka pendek dan seberapa cepat setiap deret kembali ke "
        "hubungan jangka panjang setelah guncangan.",
        r=r,
    )
    reading = M(
        "Read the long-run link first, then the adjustment terms (ec): a clear negative value for the series in "
        "front of the link means it does the correcting. Short-run terms describe the changes from period to "
        "period.",
        "Baca hubungan jangka panjang dulu, lalu suku penyesuaian (ec): nilai negatif yang jelas untuk deret di "
        "depan hubungan itu berarti deret itulah yang mengoreksi. Suku jangka pendek menggambarkan perubahan dari "
        "periode ke periode.",
    )
    fit = [
        M(
            "Log-likelihood = {l} with {n} observations.",
            "Log-likelihood = {li} dengan {n} observasi.",
            l=num(np.real(model.llf)),
            li=num_id(np.real(model.llf)),
            n=int(model.nobs),
        )
    ]
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        run(results, notes, "Cointegration rank check", coint_rank, model, alpha=alpha)
        run(results, notes, "Portmanteau", portmanteau, model, alpha=alpha)
        run(results, notes, "Multivariate Jarque-Bera", var_normality, model, alpha=alpha)
    return report(
        model=M(
            f"Vector error-correction model (VECM), {len(names)} series, rank {r}",
            f"Vector error-correction model (VECM), {len(names)} deret, rank {r}",
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


def _bg_ardl(model, alpha: float):
    """Breusch-Godfrey test on an ARDL fit (its regressors are lagged, so Durbin-Watson does not apply)."""
    import statsmodels.api as sm

    from .autocorrelation import breusch_godfrey

    X = np.asarray(model.model._x, dtype=float)
    y = np.asarray(model.model._y, dtype=float)
    ols = sm.OLS(y, X).fit()
    lags = max(1, min(4, int(y.size) // 10))
    return breusch_godfrey(ols, nlags=lags, alpha=alpha)


def explain_ardl(model, alpha: float = 0.05, checks: bool = True, case: int | None = None) -> ModelReport:
    """Plain-language reading of a statsmodels ARDL or UECM fit, with the long-run effects and bounds test."""
    skipped: list[str] = []
    from statsmodels.tsa.ardl import UECM

    kind = kind_of(model)
    inner = model.model
    y = str(inner.endog_names or "y")
    if y.startswith("D."):
        y = y[2:]
    params, pvals = _named(model, model.params), _named(model, model.pvalues)
    low, high = _ci(model, alpha)
    coefs = []
    for name in params.index:
        n = str(name)
        b = float(params[name])
        ci = ci_msg(low[name], high[name], alpha)
        dr = _dir(b)
        if n in ("const", "trend"):
            continue
        if kind == "uecm" and n == f"{y}.L1":
            sent = M(
                "{n}: the error-correction speed. Each period, about {s}% of a gap from the long-run path is "
                "closed{c}.",
                "{n}: kecepatan koreksi kesalahan. Setiap periode, sekitar {si}% selisih dari jalur jangka panjang "
                "ditutup{c}.",
                n=n,
                s=num(100 * abs(b), 0),
                si=num_id(100 * abs(b), 0),
                c=ci,
            )
        elif n.startswith(f"{y}.L") or n.startswith(f"D.{y}.L"):
            lag = n.split(".L")[-1]
            what = ("the change in " if n.startswith("D.") else "") + y
            what_id = ("perubahan " if n.startswith("D.") else "") + y
            sent = M(
                "{n}: {w} {l} period(s) earlier carries over {b} into {y} now{c}.",
                "{n}: {wi} {l} periode sebelumnya membawa {bi} ke {y} sekarang{c}.",
                n=n,
                w=what,
                wi=what_id,
                l=lag,
                b=num(b),
                bi=num_id(b),
                y=("the change in " + y) if kind == "uecm" else y,
                c=ci,
            )
            if kind == "uecm":
                sent.id = sent.id.replace(f" ke {y} sekarang", f" ke perubahan {y} sekarang")
        else:
            base, _, lag = n.rpartition(".L")
            changes = base.startswith("D.")
            var = base[2:] if changes else base
            when = ("in the same period" if lag == "0" else f"{lag} period(s) earlier") if lag else ""
            when_id = ("pada periode yang sama" if lag == "0" else f"{lag} periode sebelumnya") if lag else ""
            target = ("the change in " + y) if kind == "uecm" else y
            target_id = ("perubahan " + y) if kind == "uecm" else y
            sent = M(
                "{n}: a one-unit {ch}higher {v} {w} goes with {t} {b} {d}{c}.",
                "{n}: {chi}{v} yang satu unit lebih tinggi {wi} sejalan dengan {ti} {bi} {di}{c}.",
                n=n,
                ch="larger change, " if changes else "",
                chi="perubahan " if changes else "",
                v=var,
                w=when,
                wi=when_id,
                t=target,
                ti=target_id,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=dr[0],
                di=dr[1],
                c=ci,
            )
            sent.en = sent.en.replace("one-unit larger change, higher", "one-unit larger change in")
        coefs.append(coef(n, b, low[name], high[name], pvals[name], alpha, sent))
    sections = []
    uecm = model
    if kind == "ardl":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                uecm = UECM.from_ardl(inner).fit()
        except Exception:  # noqa: BLE001 - models without a long-run form (for example no lagged levels)
            uecm = None
    if uecm is not None:
        try:
            ci_p, ci_pv, ci_se = (_ci_named(uecm, v) for v in (uecm.ci_params, uecm.ci_pvalues, uecm.ci_bse))
            items = []
            zc = stats.norm.ppf(1 - alpha / 2)
            for nm in ci_p.index:
                if str(nm) == y:
                    continue
                lr = -float(ci_p[nm])
                se_lr = float(ci_se[nm]) if nm in ci_se.index else float("nan")
                pv_lr = float(ci_pv[nm]) if nm in ci_pv.index else float("nan")
                dr = _dir(lr)
                if str(nm) in ("const", "trend"):
                    items.append(
                        M(
                            "{n} in the long-run path: {v} ({p}).",
                            "{n} dalam jalur jangka panjang: {vi} ({p}).",
                            n=str(nm),
                            v=num(lr),
                            vi=num_id(lr),
                            p=pp(pv_lr),
                        )
                    )
                    continue
                items.append(
                    M(
                        "In the long run, a one-unit permanent rise in {n} goes with {y} {b} {d}{c} ({p}).",
                        "Dalam jangka panjang, kenaikan permanen satu unit pada {n} sejalan dengan {y} {bi} {di}{c} ({p}).",
                        n=str(nm),
                        y=y,
                        b=num(abs(lr)),
                        bi=num_id(abs(lr)),
                        d=dr[0],
                        di=dr[1],
                        c=ci_msg(lr - zc * se_lr, lr + zc * se_lr, alpha),
                        p=pp(pv_lr),
                    )
                )
            speed = float(_named(uecm, uecm.params).get(f"{y}.L1", float("nan")))
            if np.isfinite(speed):
                items.append(
                    M(
                        "Speed of adjustment: {v}. {t}",
                        "Kecepatan penyesuaian: {vi}. {ti}",
                        v=num(speed),
                        vi=num_id(speed),
                        t=(
                            f"About {num(100 * abs(speed), 0)}% of a gap from the long-run path closes each period, so "
                            f"half of it is gone after about {num(math.log(0.5) / math.log(1 + speed), 1)} periods."
                            if -1 < speed < 0
                            else "It should be between -1 and 0; outside that range the long-run reading is not reliable."
                        ),
                        ti=(
                            f"Sekitar {num_id(100 * abs(speed), 0)}% selisih dari jalur jangka panjang tertutup setiap "
                            f"periode, jadi separuhnya hilang setelah sekitar {num_id(math.log(0.5) / math.log(1 + speed), 1)} "
                            "periode."
                            if -1 < speed < 0
                            else "Nilainya seharusnya antara -1 dan 0; di luar itu bacaan jangka panjang tidak andal."
                        ),
                    )
                )
            items.append(
                M(
                    "Report these long-run effects only if the bounds test below finds a long-run link.",
                    "Laporkan efek jangka panjang ini hanya jika uji bounds di bawah menemukan hubungan jangka panjang.",
                )
            )
            sections.append((M("Long-run effects", "Efek jangka panjang"), items))
        except Exception as err:  # noqa: BLE001 - extras never break the reading
            skipped.append(f"Long-run effects could not be computed ({type(err).__name__}).")
    order = getattr(inner, "ardl_order", None)
    label = f"ARDL{tuple(order)}" if order is not None else "ARDL"
    if kind == "uecm":
        label = "Error-correction form of an ARDL model (UECM)"
    about = M(
        "An autoregressive distributed lag (ARDL) model explains {y} by its own past and by current and past "
        "values of the predictors. It works whether the series are steady or wander, as long as none is "
        "differenced twice, and it gives short-run and long-run effects.",
        "Model autoregressive distributed lag (ARDL) menjelaskan {y} dengan masa lalunya sendiri serta nilai "
        "sekarang dan masa lalu prediktor. Model ini bisa dipakai baik deret stabil maupun mengembara, asalkan "
        "tidak ada yang perlu di-differencing dua kali, dan memberi efek jangka pendek dan jangka panjang.",
        y=y,
    )
    reading = M(
        "Each lag coefficient is a short-run effect. The long-run effect of a predictor adds up all its lags and "
        "allows for the carry-over through the past of {y}.",
        "Setiap koefisien lag adalah efek jangka pendek. Efek jangka panjang sebuah prediktor menjumlahkan semua "
        "lag-nya dan memperhitungkan efek yang terbawa lewat masa lalu {y}.",
        y=y,
    )
    fit = []
    r2 = finite(getattr(model, "rsquared", None))
    if r2 is None:
        try:
            yy = np.asarray(inner._y, dtype=float)
            r2 = 1 - float(np.sum(np.asarray(model.resid) ** 2)) / float(np.sum((yy - yy.mean()) ** 2))
        except Exception:  # noqa: BLE001
            r2 = None
    if r2 is not None:
        fit.append(
            M(
                "The model explains {r}% of the variation in {y}.",
                "Model menjelaskan {ri}% variasi pada {y}.",
                r=num(100 * r2, 1),
                ri=num_id(100 * r2, 1),
                y=y if kind == "ardl" else "the change in " + y,
            )
        )
    fit.append(
        M(
            "AIC = {a}, BIC = {b}.",
            "AIC = {ai}, BIC = {bi}.",
            a=num(model.aic),
            b=num(model.bic),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
        )
    )
    results: list[Result] = []
    notes: list[str] = list(skipped)
    if checks:
        run(results, notes, "Bounds test", bounds_test, model, case=case, alpha=alpha)
        run(results, notes, "Breusch-Godfrey", _bg_ardl, model, alpha)
        from .normality import jarque_bera

        resid = np.asarray(model.resid, dtype=float)
        run(results, notes, "Jarque-Bera", jarque_bera, Residuals(resid), alpha=alpha)
        run(results, notes, "ARCH LM", arch_lm, Residuals(resid), alpha=alpha)
        if kind == "ardl":
            run(results, notes, "Stability check", stability, model)
        notes.append(
            note(
                "To choose the lag lengths, statsmodels.tsa.ardl.ardl_select_order(y, maxlag, X, maxorder, ic='bic') "
                "compares them for you.",
                "Untuk memilih panjang lag, statsmodels.tsa.ardl.ardl_select_order(y, maxlag, X, maxorder, ic='bic') "
                "membandingkannya untuk Anda.",
            )
        )
    return report(
        model=M(
            label,
            label.replace(
                "Error-correction form of an ARDL model", "Bentuk koreksi kesalahan dari model ARDL"
            ),
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


_VOL_NAMES = {
    "GARCH": ("GARCH", "GARCH"),
    "EGARCH": ("EGARCH (exponential GARCH)", "EGARCH (GARCH eksponensial)"),
    "ARCH": ("ARCH", "ARCH"),
    "HARCH": ("HARCH (heterogeneous ARCH)", "HARCH (ARCH heterogen)"),
    "FIGARCH": ("FIGARCH (fractionally integrated GARCH)", "FIGARCH (GARCH terintegrasi pecahan)"),
    "APARCH": ("APARCH (asymmetric power ARCH)", "APARCH (ARCH pangkat asimetris)"),
    "ConstantVariance": ("constant variance", "varians konstan"),
    "EWMAVariance": ("EWMA (RiskMetrics) variance", "varians EWMA (RiskMetrics)"),
}


def explain_garch(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a volatility model fitted with the ``arch`` package."""
    skipped: list[str] = []
    params, pvals = model.params, model.pvalues
    ci = model.conf_int(alpha=alpha)
    g = _garch_parts(model)
    vol = g["vol"]
    o = len(g["gammas"])
    vname = _VOL_NAMES.get(vol, (vol, vol))
    if vol == "GARCH" and o:
        vname = (
            ("GJR-GARCH (threshold GARCH)", "GJR-GARCH (GARCH ambang)")
            if g["power"] == 2.0
            else ("TARCH (threshold ARCH)", "TARCH (ARCH ambang)")
        )
    dist = type(model.model.distribution).__name__
    dist_txt = {
        "Normal": ("normal (bell-shaped) errors", "galat normal (berbentuk lonceng)"),
        "StudentsT": ("Student's t errors (fatter tails)", "galat Student t (ekor lebih tebal)"),
        "SkewStudent": ("skewed t errors", "galat t menceng"),
        "GeneralizedError": ("generalized error distribution (GED)", "distribusi galat umum (GED)"),
    }.get(dist, (dist, dist))
    mean_name = type(model.model).__name__
    y = str(getattr(model.model, "_y_series", pd.Series(dtype=float)).name or "the series")
    coefs = []
    for name in params.index:
        n = str(name)
        b = float(params[name])
        lo, hi = float(ci.loc[name].iloc[0]), float(ci.loc[name].iloc[1])
        c = ci_msg(lo, hi, alpha)
        if n in ("mu", "Const"):
            sent = M(
                "{n}: the average value of {y} per period is {b}{c}.",
                "{n}: nilai rata-rata {y} per periode adalah {bi}{c}.",
                n=n,
                y=y,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n == "omega":
            sent = M(
                "{n}: the baseline variance that is always there ({b}){c}.",
                "{n}: varians dasar yang selalu ada ({bi}){c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n.startswith("alpha["):
            sent = (
                M(
                    "{n}: {b} of last period's squared surprise feeds into this period's variance. Large surprises "
                    "raise the risk for the periods that follow{c}.",
                    "{n}: {bi} dari kuadrat kejutan periode lalu masuk ke varians periode ini. Kejutan besar menaikkan "
                    "risiko untuk periode berikutnya{c}.",
                    n=n,
                    b=num(b),
                    bi=num_id(b),
                    c=c,
                )
                if vol != "EGARCH"
                else M(
                    "{n}: the size of last period's surprise raises the log of the variance by {b} per unit{c}.",
                    "{n}: besar kejutan periode lalu menaikkan log varians sebesar {bi} per unit{c}.",
                    n=n,
                    b=num(b),
                    bi=num_id(b),
                    c=c,
                )
            )
        elif n.startswith("gamma["):
            sent = (
                M(
                    "{n}: bad news (a negative surprise) adds an extra {b} to the risk compared with good news of the "
                    "same size. This is the leverage effect{c}.",
                    "{n}: kabar buruk (kejutan negatif) menambah risiko ekstra {bi} dibanding kabar baik berukuran sama. "
                    "Inilah efek leverage{c}.",
                    n=n,
                    b=num(b),
                    bi=num_id(b),
                    c=c,
                )
                if vol != "EGARCH"
                else M(
                    "{n}: the sign of the surprise moves the log variance by {b}; a negative value means bad news raises "
                    "the risk more{c}.",
                    "{n}: tanda kejutan menggerakkan log varians sebesar {bi}; nilai negatif berarti kabar buruk lebih "
                    "menaikkan risiko{c}.",
                    n=n,
                    b=num(b),
                    bi=num_id(b),
                    c=c,
                )
            )
        elif n.startswith("beta["):
            sent = M(
                "{n}: {b} of last period's variance carries over, so volatility, once high, stays high for a "
                "while{c}.",
                "{n}: {bi} dari varians periode lalu terbawa, jadi volatilitas yang sudah tinggi tetap tinggi untuk "
                "beberapa waktu{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n == "nu":
            sent = M(
                "{n}: degrees of freedom of the t distribution ({b}). Below about 10, extreme periods happen far "
                "more often than a bell curve allows{c}.",
                "{n}: derajat bebas distribusi t ({bi}). Di bawah sekitar 10, periode ekstrem terjadi jauh lebih "
                "sering daripada yang dimungkinkan kurva lonceng{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n == "lambda":
            sent = M(
                "{n}: skewness of the errors ({b}); negative means large falls are more common than large rises{c}.",
                "{n}: kemencengan galat ({bi}); negatif berarti penurunan besar lebih sering daripada kenaikan "
                "besar{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n == "d":
            sent = M(
                "{n}: the long-memory parameter ({b}); between 0 and 1, shocks fade very slowly{c}.",
                "{n}: parameter memori panjang ({bi}); antara 0 dan 1, guncangan memudar sangat lambat{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif n == "delta":
            sent = M(
                "{n}: the power applied to the volatility ({b}){c}.",
                "{n}: pangkat yang dikenakan pada volatilitas ({bi}){c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        else:
            dr = _dir(b)
            sent = M(
                "{n}: a term of the average model; each one-unit increase goes with {y} {b} {d}{c}.",
                "{n}: suku model rata-rata; setiap kenaikan satu unit sejalan dengan {y} {bi} {di}{c}.",
                n=n,
                y=y,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=dr[0],
                di=dr[1],
                c=c,
            )
        coefs.append(coef(n, b, lo, hi, pvals[name], alpha, sent))
    about = M(
        "A {v} model with {d}. It models how the size of the risk (volatility) changes over time: after a large "
        "surprise the risk goes up, then slowly calms down. It is the standard model for returns on shares, "
        "currencies and other prices.",
        "Model {vi} dengan {di}. Model ini memodelkan bagaimana besar risiko (volatilitas) berubah dari waktu ke "
        "waktu: setelah kejutan besar risiko naik, lalu perlahan mereda. Ini model standar untuk return saham, "
        "mata uang dan harga lain.",
        v=vname[0],
        vi=vname[1],
        d=dist_txt[0],
        di=dist_txt[1],
    )
    reading = M(
        "Read persistence and half-life first: they say how long a burst of risk lasts. The average model "
        "({m}) says where the series is heading; the variance terms say how sure you can be.",
        "Baca persistensi dan waktu paruh dulu: keduanya menunjukkan berapa lama lonjakan risiko bertahan. Model "
        "rata-rata ({m}) menunjukkan arah deret; suku varians menunjukkan seberapa yakin Anda bisa.",
        m=mean_name,
    )
    fit = []
    if g["integrated"]:
        fit.append(
            M(
                "Persistence = {p}, at or within 0.001 of 1: shocks to the risk practically never fade, so there "
                "is no long-run level of volatility to report.",
                "Persistensi = {pi}, sama dengan atau dalam jarak 0,001 dari 1: guncangan pada risiko praktis tidak "
                "pernah memudar, jadi tidak ada tingkat volatilitas jangka panjang untuk dilaporkan.",
                p=num(g["persistence"], 4),
                pi=num_id(g["persistence"], 4),
            )
        )
    elif np.isfinite(g["persistence"]):
        fit.append(
            M(
                "Persistence = {p}, so half of a shock to the risk fades in about {h} periods.",
                "Persistensi = {pi}, jadi separuh guncangan pada risiko memudar dalam sekitar {hi} periode.",
                p=num(g["persistence"]),
                pi=num_id(g["persistence"]),
                h=num(g["half_life"], 1),
                hi=num_id(g["half_life"], 1),
            )
        )
    if np.isfinite(g["long_run_variance"]):
        fit.append(
            M(
                "The long-run volatility (standard deviation) the model returns to is {s} per period.",
                "Volatilitas jangka panjang (simpangan baku) yang dituju model adalah {si} per periode.",
                s=num(math.sqrt(g["long_run_variance"])),
                si=num_id(math.sqrt(g["long_run_variance"])),
            )
        )
    fit.append(
        M(
            "Log-likelihood = {l}, AIC = {a}, BIC = {b}.",
            "Log-likelihood = {li}, AIC = {ai}, BIC = {bi}.",
            l=num(model.loglikelihood),
            a=num(model.aic),
            b=num(model.bic),
            li=num_id(model.loglikelihood),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
        )
    )
    sections = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = model.forecast(horizon=5, reindex=False)
        v = np.asarray(fc.variance, dtype=float)[-1]
        items = [
            M(
                "{i} period(s) ahead: expected volatility {s}.",
                "{i} periode ke depan: volatilitas yang diharapkan {si}.",
                i=i + 1,
                s=num(math.sqrt(v[i])),
                si=num_id(math.sqrt(v[i])),
            )
            for i in range(v.size)
        ]
        sections.append((M("Volatility forecasts", "Prediksi volatilitas"), items))
    except Exception as err:  # noqa: BLE001 - extras never break the reading
        skipped.append(f"Volatility forecasts could not be computed ({type(err).__name__}).")
    results: list[Result] = []
    notes: list[str] = list(skipped)
    if checks:
        z = _series(model.std_resid)
        lags = default_lags(z.size)
        _ljung(results, notes, z, lags, alpha)
        run(results, notes, "McLeod-Li", mcleod_li, z, lags=lags, alpha=alpha)
        run(results, notes, "ARCH LM", arch_lm, model, alpha=alpha)
        if np.isfinite(g["persistence"]):
            run(results, notes, "Volatility persistence", garch_persistence, model)
        run(results, notes, "Sign bias", sign_bias, model, alpha=alpha)
        if dist == "Normal":
            from .normality import jarque_bera

            run(results, notes, "Jarque-Bera", jarque_bera, Residuals(z), alpha=alpha)
        else:
            notes.append(
                "The bell-shape (Jarque-Bera) check was not run: the model already uses a non-normal error "
                f"distribution ({dist}), chosen because extreme periods are common."
            )
    return report(
        model=M(
            f"{vname[0]} volatility model ({mean_name} mean)",
            f"Model volatilitas {vname[1]} (rata-rata {mean_name})",
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


def explain_markov(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a statsmodels Markov switching model."""
    inner = model.model
    k = int(inner.k_regimes)
    params, pvals = _named(model, model.params), _named(model, model.pvalues)
    low, high = _ci(model, alpha)
    y = str(inner.endog_names or "y")
    coefs = []
    for name in params.index:
        n = str(name)
        b = float(params[name])
        c = ci_msg(low[name], high[name], alpha)
        if n.startswith("p["):
            continue  # transition probabilities are read below
        reg = n[n.rfind("[") + 1 : -1] if n.endswith("]") else None
        base = n[: n.rfind("[")] if reg is not None else n
        where_en = f"in regime {reg}" if reg is not None else "in every regime"
        where_id = f"pada rezim {reg}" if reg is not None else "pada setiap rezim"
        if base in ("const", "intercept"):
            sent = M(
                "{n}: the average level of {y} {w} is {b}{c}.",
                "{n}: tingkat rata-rata {y} {wi} adalah {bi}{c}.",
                n=n,
                y=y,
                w=where_en,
                wi=where_id,
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif base.startswith("sigma2"):
            sent = M(
                "{n}: the spread of the surprises {w} (variance {b}; typical size {s}){c}.",
                "{n}: sebaran kejutan {wi} (varians {bi}; ukuran umum {si}){c}.",
                n=n,
                w=where_en,
                wi=where_id,
                b=num(b),
                bi=num_id(b),
                s=num(math.sqrt(max(b, 0))),
                si=num_id(math.sqrt(max(b, 0))),
                c=c,
            )
        elif base.startswith("ar.L"):
            sent = M(
                "{n}: {w}, each value carries over {b} of the value {l} period(s) earlier{c}.",
                "{n}: {wi}, setiap nilai membawa {bi} dari nilai {l} periode sebelumnya{c}.",
                n=n,
                w=where_en,
                wi=where_id,
                b=num(b),
                bi=num_id(b),
                l=base.split("L")[-1],
                c=c,
            )
        else:
            dr = _dir(b)
            sent = M(
                "{n}: {w}, each one-unit increase in {v} goes with {y} {b} {d}{c}.",
                "{n}: {wi}, setiap kenaikan satu unit pada {v} sejalan dengan {y} {bi} {di}{c}.",
                n=n,
                w=where_en,
                wi=where_id,
                v=base,
                y=y,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=dr[0],
                di=dr[1],
                c=c,
            )
        coefs.append(coef(n, b, low[name], high[name], pvals[name], alpha, sent))
    sections = []
    trans = np.asarray(model.regime_transition, dtype=float)[..., 0]  # [to, from]
    durations = np.asarray(model.expected_durations, dtype=float).ravel()
    probs = np.asarray(model.smoothed_marginal_probabilities, dtype=float)
    if probs.ndim == 1:
        probs = probs[:, None]
    share = probs.mean(axis=0)
    items = []
    for j in range(k):
        stay = float(trans[j, j])
        items.append(
            M(
                "Regime {j}: once in it, the chance of staying next period is {s}, so a spell lasts about {d} "
                "periods on average. The data spend about {sh} of the time in it.",
                "Rezim {j}: begitu berada di sana, peluang tetap pada periode berikutnya {si}, jadi satu masa "
                "berlangsung rata-rata sekitar {di} periode. Data berada di rezim ini sekitar {shi} dari waktu.",
                j=j,
                s=num(stay),
                si=num_id(stay),
                d=num(durations[j], 1),
                di=num_id(durations[j], 1),
                sh=f"{num(100 * share[j], 0)}%",
                shi=f"{num_id(100 * share[j], 0)}%",
            )
        )
    last = probs[-1]
    j_last = int(np.argmax(last))
    items.append(
        M(
            "In the last period the data were most likely in regime {j} (probability {p}).",
            "Pada periode terakhir data paling mungkin berada di rezim {j} (peluang {pi}).",
            j=j_last,
            p=num(float(last[j_last])),
            pi=num_id(float(last[j_last])),
        )
    )
    sections.append((M("Regimes and how long they last", "Rezim dan berapa lama bertahan"), items))
    about = M(
        "A Markov switching model lets {y} follow {k} different regimes, such as growth and recession, and "
        "estimates when each one held. The regime is not observed; the model works out the probability of each "
        "one, period by period, and how likely it is to switch.",
        "Model Markov switching membiarkan {y} mengikuti {k} rezim berbeda, misalnya pertumbuhan dan resesi, dan "
        "memperkirakan kapan masing-masing berlaku. Rezim tidak teramati; model menghitung peluang setiap rezim, "
        "periode demi periode, dan seberapa mungkin berpindah.",
        y=y,
        k=k,
    )
    reading = M(
        "The numbers in square brackets are regime labels. The labels themselves are arbitrary: read the regime "
        "means and spreads to see which regime is which.",
        "Angka dalam kurung siku adalah label rezim. Labelnya sendiri sembarang: baca rata-rata dan sebaran "
        "tiap rezim untuk mengetahui rezim mana yang mana.",
    )
    fit = [
        M(
            "Log-likelihood = {l}, AIC = {a}, BIC = {b}.",
            "Log-likelihood = {li}, AIC = {ai}, BIC = {bi}.",
            l=num(model.llf),
            a=num(model.aic),
            b=num(model.bic),
            li=num_id(model.llf),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
        )
    ]
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        run(results, notes, "Regime classification", regime_clarity, model)
        notes.append(
            note(
                "The usual likelihood ratio test cannot tell whether a second regime is needed, because the switching "
                "probabilities are not defined without it (Hansen, 1992). Compare with a model without switching "
                "using BIC, and check that the regime dates make sense.",
                "Uji likelihood ratio biasa tidak bisa menentukan apakah rezim kedua diperlukan, karena peluang "
                "perpindahan tidak terdefinisi tanpa rezim itu (Hansen, 1992). Bandingkan dengan model tanpa "
                "perpindahan memakai BIC, dan pastikan tanggal rezim masuk akal.",
            )
        )
    return report(
        model=M(
            f"Markov switching model with {k} regimes ({type(inner).__name__})",
            f"Model Markov switching dengan {k} rezim ({type(inner).__name__})",
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=_title(model),
        sections=sections,
    )


READERS = {
    "arima": explain_arima,
    "var": explain_var,
    "vecm": explain_vecm,
    "ardl": explain_ardl,
    "uecm": explain_ardl,
    "garch": explain_garch,
    "markov": explain_markov,
}
