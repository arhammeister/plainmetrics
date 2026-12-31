"""Models for outcomes that are categories: ordered, unordered and matched choices.

One call fits each model the way the reference software does:

- :func:`ordered` - ordered logit or probit (like R's ``MASS::polr``),
- :func:`multinomial` - multinomial logit (like R's ``nnet::multinom``),
- :func:`conditional_logit` - conditional (fixed effects) logit for matched
  groups or choice sets (like R's ``survival::clogit``).

Two checks suit them:

- :func:`brant` - are the effects the same at every cut point of an ordered
  outcome (parallel lines, also called proportional odds)?
- :func:`iia` - Hausman-McFadden test: does dropping one option change the
  odds between the others (independence of irrelevant alternatives)?

:func:`plainmetrics.explain` reads all three models in plain language.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._bilingual import Spec, make_result
from ._compat import check_alpha
from ._fitting import check_column, check_formula, check_frame, no_intercept, plain_outcome
from ._result import Result, format_number, p_phrase

_LINKS = ("logit", "probit")

# ---------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------


def ordered(formula: str, data: pd.DataFrame, link: str = "logit"):
    """Fit an ordered logit or probit model in one call.

    Use it when the outcome is a set of ordered categories, such as a 1-5
    satisfaction score or "low / medium / high". The model assumes a hidden
    (latent) score behind the answer; each predictor shifts that score, and
    cut points split it into the categories.

    Parameters
    ----------
    formula : str
        For example ``"satisfaction ~ income + age"``. Do not add an intercept:
        the cut points play that role.
    data : pandas.DataFrame
    link : {"logit", "probit"}, default "logit"
        "logit" gives odds ratios (proportional odds model); "probit" uses the
        normal curve.

    Returns
    -------
    statsmodels OrderedResults
        Read it with ``pm.explain(model)``.

    Notes
    -----
    The outcome's categories are taken in sorted order, or in the order of
    an ordered pandas Categorical if you give one. Estimates match R's
    ``MASS::polr`` (Venables & Ripley, 2002).
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    data = check_frame(data)
    if link not in _LINKS:
        raise ValueError(f"link must be 'logit' or 'probit'; got {link!r}.")
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    df = data.copy()
    y = df[y_name]
    if not (isinstance(y.dtype, pd.CategoricalDtype) and y.cat.ordered):
        values = y.dropna()
        if pd.api.types.is_numeric_dtype(values) and np.allclose(values, np.round(values)):
            y = y.round().astype("Int64")
        levels = sorted(y.dropna().unique())
        if not pd.api.types.is_numeric_dtype(y.dropna()):
            warnings.warn(
                f"The categories of {y_name!r} are text, so they were put in alphabetical order: "
                f"{', '.join(map(str, levels))}. If that is not their real order, pass an ordered "
                "pandas Categorical, for example pd.Categorical(df.y, ['low', 'mid', 'high'], ordered=True).",
                UserWarning,
                stacklevel=2,
            )
        df[y_name] = pd.Categorical(y, categories=levels, ordered=True)
    n_levels = len(df[y_name].cat.categories)
    if n_levels < 3:
        raise ValueError(
            f"{y_name!r} has {n_levels} categories. An ordered model needs at least 3; with 2, use "
            "smf.logit or smf.probit."
        )
    rhs = right.replace("0 +", "").strip() if right.startswith("0 +") else right
    model = OrderedModel.from_formula(f"{y_name} ~ {rhs}", df, distr=link)
    return model.fit(method="newton", disp=0, maxiter=200)


def multinomial(formula: str, data: pd.DataFrame, base: Any = None):
    """Fit a multinomial logit model in one call.

    Use it when the outcome is one of three or more options with no order,
    such as the brand someone buys or how they travel to work.

    Parameters
    ----------
    formula : str
        For example ``"mode ~ income + distance"``. The outcome can hold text.
    data : pandas.DataFrame
    base : optional
        The option every other option is compared with. Defaults to the
        first in sorted order (as in R).

    Returns
    -------
    statsmodels MNLogit results
        ``model.model.pm_labels`` lists the options in model order, base first.

    Notes
    -----
    Estimates match R's ``nnet::multinom`` (Venables & Ripley, 2002).
    """
    import statsmodels.formula.api as smf

    data = check_frame(data)
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    df = data.copy()
    y = df[y_name]
    if isinstance(y.dtype, pd.CategoricalDtype):
        levels = [lv for lv in y.cat.categories if (y == lv).any()]
    else:
        levels = sorted(y.dropna().unique(), key=lambda v: (str(type(v)), v))
    if base is not None:
        if base not in levels:
            raise ValueError(f"base={base!r} is not one of the options: {levels}.")
        levels = [base] + [lv for lv in levels if lv != base]
    if len(levels) < 3:
        raise ValueError(
            f"{y_name!r} has {len(levels)} options. A multinomial model needs at least 3; with 2, use smf.logit."
        )
    codes = pd.Series(pd.Categorical(y, categories=levels).codes, index=df.index).astype(float)
    codes[codes < 0] = np.nan
    df[y_name] = codes
    res = smf.mnlogit(f"{y_name} ~ {right}", df).fit(method="newton", disp=0, maxiter=200)
    res.model.pm_labels = [str(lv) for lv in levels]
    return res


def conditional_logit(formula: str, data: pd.DataFrame, group: str):
    """Fit a conditional logit model in one call.

    Use it for matched groups or choice sets: each ``group`` is a matched
    case-control set, a person's choice among options, or a person followed
    over time (then it is the fixed effects logit). The model compares rows
    only within the same group, so anything shared by the whole group drops
    out.

    Parameters
    ----------
    formula : str
        For example ``"case ~ smoker + age"``; the outcome is 0 or 1. An
        intercept is not possible and is left out for you.
    data : pandas.DataFrame
    group : str
        The column that says which group each row belongs to.

    Returns
    -------
    statsmodels ConditionalLogit results

    Notes
    -----
    Estimates match R's ``survival::clogit`` (exact conditional likelihood).
    Groups where every row has the same outcome carry no information and
    are left out by the method itself.
    """
    from statsmodels.discrete.conditional_models import ConditionalLogit

    data = check_frame(data)
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    check_column(data, group, "group")
    y = pd.to_numeric(data[y_name], errors="coerce")
    if not set(y.dropna().unique()) <= {0, 1}:
        raise ValueError(f"{y_name!r} must be coded 0 and 1 for a conditional logit.")
    res = ConditionalLogit.from_formula(f"{y_name} ~ {no_intercept(right)}", groups=group, data=data).fit(
        disp=0, method="newton", maxiter=200
    )
    res.model.pm_group_name = group
    return res


# ---------------------------------------------------------------------------------------------
# Brant test of parallel lines
# ---------------------------------------------------------------------------------------------

_BRANT = Spec(
    key="brant",
    test=("Brant test (parallel lines)", "Uji Brant (garis sejajar)"),
    checks=(
        "Whether each predictor has the same effect at every cut point of the ordered outcome, as the "
        "ordered model assumes. This is called the parallel lines (proportional odds) assumption.",
        "Apakah setiap prediktor punya efek yang sama di setiap titik potong hasil berurutan, seperti yang "
        "diasumsikan model berurutan. Ini disebut asumsi garis sejajar (proportional odds).",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The effects are not the same at every cut point ({p}, below {alpha}). The clearest "
                "break is in {worst}.",
                "Efeknya tidak sama di setiap titik potong ({p}, di bawah {alpha}). Pelanggaran paling jelas "
                "ada pada {worst}.",
            ),
            "meaning": (
                "One coefficient per predictor is too simple here: at least one predictor matters more "
                "for some steps of the outcome than for others. Its single coefficient is an average that "
                "can hide this.{refit}",
                "Satu koefisien per prediktor terlalu sederhana di sini: setidaknya satu prediktor lebih "
                "berpengaruh pada sebagian tingkat hasil dibanding tingkat lainnya. Koefisien tunggalnya adalah "
                "rata-rata yang bisa menyembunyikan hal ini.{refit_id}",
            ),
            "next_step": (
                "Look at details['variables'] to see which predictors break the assumption. With a large "
                "sample, small breaks also show up, so compare the separate cut-point effects in "
                "details['binary_coefficients']. If they differ a lot, use a model that lets those "
                "predictors vary by cut point (a partial proportional odds or generalized ordered logit), "
                "or a multinomial logit (pm.multinomial).",
                "Lihat details['variables'] untuk mengetahui prediktor mana yang melanggar asumsi. Pada sampel "
                "besar, pelanggaran kecil juga terdeteksi, jadi bandingkan efek tiap titik potong di "
                "details['binary_coefficients']. Jika bedanya besar, gunakan model yang membolehkan efek "
                "prediktor itu berbeda per titik potong (partial proportional odds atau generalized ordered "
                "logit), atau logit multinomial (pm.multinomial).",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the effects differ between cut points ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa efeknya berbeda antar titik potong ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "One coefficient per predictor describes the data well, so the ordered model's reading "
                "holds: each predictor pushes the whole outcome up or down by the same amount.{refit}",
                "Satu koefisien per prediktor sudah menggambarkan data dengan baik, jadi tafsiran model "
                "berurutan berlaku: setiap prediktor menggeser seluruh hasil naik atau turun dengan besar yang "
                "sama.{refit_id}",
            ),
            "next_step": (
                "No change needed for this issue. Report the test with the model.",
                "Tidak perlu perubahan untuk masalah ini. Laporkan uji ini bersama modelnya.",
            ),
        },
    },
    assumes=(
        "each predictor has the same effect at every cut point (parallel lines)",
        "setiap prediktor punya efek yang sama di setiap titik potong (garis sejajar)",
    ),
    writeup=(
        "chi2",
        "The Brant test showed that the parallel lines assumption did not hold ({s}).",
        "The Brant test gave no clear sign against the parallel lines assumption ({s}).",
    ),
)


def _ordered_parts(model):
    inner: Any = getattr(model, "model", None)
    if type(inner).__name__ != "OrderedModel":
        raise TypeError(
            "Expected a fitted ordered model, for example pm.ordered('y ~ x1 + x2', data=df) or "
            "OrderedModel(...).fit()."
        )
    y = np.asarray(inner.endog, dtype=np.int64).ravel()
    X = np.asarray(inner.exog, dtype=np.float64)
    names = list(inner.exog_names)[: X.shape[1]]
    return inner, y, X, names


def brant(model, alpha: float = 0.05) -> Result:
    """Brant test: does each predictor have the same effect at every cut point?

    An ordered model with J categories splits the outcome at J - 1 cut points
    but gives each predictor a single coefficient. The Brant test fits a
    separate yes/no logit for each cut point ("above cut point j or not") and
    checks whether the coefficients agree.

    Parameters
    ----------
    model : fitted ordered model (from :func:`ordered` or statsmodels' OrderedModel)
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["variables"]`` holds a test for each predictor;
        ``details["binary_coefficients"]`` the coefficient at each cut point.

    Notes
    -----
    Follows Brant (1990) exactly as R's ``brant`` package does; the statistic
    matches ``brant::brant(polr_model)``. The test is defined for ordered
    logit. For an ordered probit the same yes/no logits are used, which tests
    the same idea (the result says so). Needs at least 3 categories.
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    inner, y, X, names = _ordered_parts(model)
    J = int(y.max()) + 1
    if J < 3:
        raise ValueError("The Brant test needs an outcome with at least 3 categories.")
    K = X.shape[1]
    Xc = np.column_stack([np.ones(len(y)), X])
    betas, covs, pis = [], [], []
    for m in range(1, J):
        z = (y >= m).astype(float)
        if min(z.sum(), (1 - z).sum()) < 5:
            raise ValueError(
                f"Fewer than 5 cases fall on one side of cut point {m}, so the yes/no logits behind the test "
                "cannot be fitted reliably. Merge sparse categories first."
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.Logit(z, Xc).fit(disp=0, maxiter=200)
        if not fit.mle_retvals.get("converged", True):
            raise ValueError(
                f"The yes/no logit for cut point {m} did not converge; merge sparse categories first."
            )
        betas.append(np.asarray(fit.params)[1:])
        covs.append(np.asarray(fit.cov_params())[1:, 1:])
        pis.append(np.asarray(fit.predict()))
    var = np.zeros(((J - 1) * K, (J - 1) * K))
    for m in range(J - 1):
        var[m * K : (m + 1) * K, m * K : (m + 1) * K] = covs[m]
    for m in range(J - 2):
        for ell in range(m + 1, J - 1):
            wm = pis[m] * (1 - pis[m])
            wl = pis[ell] * (1 - pis[ell])
            wml = pis[ell] - pis[m] * pis[ell]
            a = np.linalg.solve(Xc.T @ (Xc * wm[:, None]), Xc.T @ (Xc * wml[:, None]))
            block = (a @ np.linalg.inv(Xc.T @ (Xc * wl[:, None])))[1:, 1:]
            var[m * K : (m + 1) * K, ell * K : (ell + 1) * K] = block
            var[ell * K : (ell + 1) * K, m * K : (m + 1) * K] = block.T
    beta_star = np.concatenate(betas)
    D = np.zeros(((J - 2) * K, (J - 1) * K))
    for i in range(J - 2):
        D[i * K : (i + 1) * K, :K] = np.eye(K)
        D[i * K : (i + 1) * K, (i + 1) * K : (i + 2) * K] = -np.eye(K)

    def wald(idx_rows, idx_cols):
        d = D[np.ix_(idx_rows, idx_cols)]
        b = beta_star[idx_cols]
        v = var[np.ix_(idx_cols, idx_cols)]
        diff = d @ b
        return float(diff @ np.linalg.solve(d @ v @ d.T, diff))

    all_rows = list(range((J - 2) * K))
    all_cols = list(range((J - 1) * K))
    stat = wald(all_rows, all_cols)
    df = (J - 2) * K
    pval = float(stats.chi2.sf(stat, df))
    per_var = []
    for k, name in enumerate(names):
        cols = list(range(k, (J - 1) * K, K))
        rows = [i * K + k for i in range(J - 2)]
        s = wald(rows, cols)
        per_var.append({"variable": name, "chi2": s, "df": J - 2, "p_value": float(stats.chi2.sf(s, J - 2))})
    problem = pval < alpha
    bad = sorted((v for v in per_var if v["p_value"] < alpha), key=lambda v: v["p_value"])
    worst = bad[0]["variable"] if bad else min(per_var, key=lambda v: v["p_value"])["variable"]
    probit = "norm" in type(inner.distr).__name__
    refit = (
        " The model is an ordered probit; the Brant test is defined for logit, so it was run on the "
        "matching yes/no logits, which tests the same idea."
        if probit
        else ""
    )
    refit_id = (
        " Modelnya probit berurutan; uji Brant didefinisikan untuk logit, jadi uji dijalankan pada logit "
        "ya/tidak yang sepadan, yang menguji gagasan yang sama."
        if probit
        else ""
    )
    coef_table = {name: [float(b[k]) for b in betas] for k, name in enumerate(names)}
    return make_result(
        _BRANT,
        "problem" if problem else "ok",
        params={
            "p": p_phrase(pval),
            "alpha": f"{alpha:g}",
            "worst": worst,
            "refit": refit,
            "refit_id": refit_id,
        },
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="chi-squared",
        details={
            "df": df,
            "variables": per_var,
            "flagged": [v["variable"] for v in bad],
            "binary_coefficients": coef_table,
            "categories": J,
            "probit_model": bool(probit),
        },
    )


# ---------------------------------------------------------------------------------------------
# Hausman-McFadden test of independence of irrelevant alternatives
# ---------------------------------------------------------------------------------------------

_IIA = Spec(
    key="iia",
    test=("Hausman-McFadden test (independence of irrelevant alternatives)", "Uji Hausman-McFadden (IIA)"),
    checks=(
        "Whether the odds between any two options stay the same when another option is taken away. "
        "The multinomial logit assumes they do; this is called independence of irrelevant alternatives "
        "(IIA). Each option is dropped in turn and the model is fitted again.",
        "Apakah odds antara dua pilihan tetap sama ketika pilihan lain dihilangkan. Logit multinomial "
        "mengasumsikan demikian; ini disebut independence of irrelevant alternatives (IIA). Setiap pilihan "
        "dihilangkan bergantian lalu model diestimasi ulang.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "Dropping {worst} changes the odds between the other options ({p}, below {alpha}).",
                "Menghilangkan {worst} mengubah odds antara pilihan-pilihan lain ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "The options are not independent of each other: some are close substitutes, the way a "
                "red bus and a blue bus are. The multinomial logit then gets the shift between options "
                "wrong when one changes or disappears. The test is also known to reject too often in samples "
                "of a few hundred (Cheng & Long, 2007), so first ask whether some options really are alike.",
                "Pilihan-pilihan itu tidak saling bebas: sebagian merupakan pengganti dekat, seperti bus merah "
                "dan bus biru. Logit multinomial lalu keliru menggambarkan perpindahan antar pilihan ketika satu "
                "pilihan berubah atau hilang. Uji ini juga dikenal terlalu sering menolak pada sampel beberapa ratus "
                "kasus (Cheng & Long, 2007), jadi pertimbangkan dulu apakah ada pilihan yang memang mirip.",
            ),
            "next_step": (
                "Group similar options and use a nested logit, or a model that lets options be related, such "
                "as a multinomial probit or a mixed logit. If you only need how each predictor moves each "
                "option's chance, the percentage points from pm.explain() are still a fair summary.",
                "Kelompokkan pilihan yang mirip dan gunakan logit bersarang (nested logit), atau model yang "
                "membolehkan pilihan saling terkait, seperti probit multinomial atau mixed logit. Jika Anda hanya "
                "butuh efek tiap prediktor pada peluang tiap pilihan, efek marginal rata-rata dari pm.explain() "
                "tetap ringkasan yang wajar.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that dropping an option changes the odds between the others ({p}, not "
                "below {alpha}).",
                "Tidak ada tanda jelas bahwa menghilangkan satu pilihan mengubah odds antara pilihan lain ({p}, "
                "tidak di bawah {alpha}).",
            ),
            "meaning": (
                "The independence (IIA) assumption looks reasonable, so the multinomial logit is a fair "
                "model for these options. The test has modest power in small samples.",
                "Asumsi independensi (IIA) tampak wajar, jadi logit multinomial adalah model yang layak untuk "
                "pilihan-pilihan ini. Daya uji ini terbatas pada sampel kecil.",
            ),
            "next_step": (
                "No change needed for this issue. Say in your write-up that the IIA assumption was tested.",
                "Tidak perlu perubahan untuk masalah ini. Sebutkan dalam laporan bahwa asumsi IIA sudah diuji.",
            ),
        },
        "unclear": {
            "verdict": (
                "The test gave no usable answer: its statistic came out negative when {worst} was dropped, "
                "and no other drop flags a problem.",
                "Uji tidak memberi jawaban yang bisa dipakai: statistiknya negatif ketika {worst} dihilangkan, "
                "dan tidak ada penghilangan lain yang menunjukkan masalah.",
            ),
            "meaning": (
                "A negative value happens when the two models' standard errors do not line up, which is "
                "common in small samples. Hausman and McFadden (1984) read it as no evidence against IIA, "
                "but it is not proof either.",
                "Nilai negatif muncul ketika standard error kedua model tidak sejalan, yang umum pada sampel "
                "kecil. Hausman dan McFadden (1984) membacanya sebagai tidak ada bukti yang menentang IIA, tetapi "
                "itu juga bukan bukti.",
            ),
            "next_step": (
                "Ask whether any options are close substitutes. If they are, fit a nested logit as a check.",
                "Pertimbangkan apakah ada pilihan yang merupakan pengganti dekat. Jika ada, estimasi logit "
                "bersarang sebagai pembanding.",
            ),
        },
    },
    assumes=(
        "the odds between any two options do not depend on the other options (IIA)",
        "odds antara dua pilihan tidak bergantung pada pilihan lain (IIA)",
    ),
    writeup=(
        "chi2",
        "The Hausman-McFadden test rejected independence of irrelevant alternatives ({s}).",
        "The Hausman-McFadden test gave no clear sign against independence of irrelevant alternatives ({s}).",
    ),
)


def _mnlogit_parts(model):
    inner: Any = getattr(model, "model", None)
    if type(inner).__name__ != "MNLogit":
        raise TypeError(
            "Expected a fitted multinomial logit, for example pm.multinomial('y ~ x1 + x2', data=df) or "
            "smf.mnlogit(...).fit()."
        )
    y = np.asarray(inner.endog, dtype=np.int64).ravel()
    X = np.asarray(inner.exog, dtype=np.float64)
    labels = getattr(inner, "pm_labels", None)
    if labels is None:
        ymap = getattr(inner, "_ynames_map", None) or {}
        labels = [str(ymap.get(i, i)) for i in range(int(inner.J))]
    return inner, y, X, list(labels)


def _relative_to(params: np.ndarray, cov: np.ndarray, K: int, J: int, base: int):
    """Coefficients and covariance of a multinomial logit re-expressed with option ``base`` as base.

    ``params`` stacks the K coefficients of options 1..J-1 (option 0 is the base).
    Returns a dict option -> (coef vector) and the covariance in that order.
    """
    full = np.zeros((J, K))
    full[1:] = params.reshape(J - 1, K)
    # Linear map from the stacked params to the re-based stacked params.
    rows = []
    others = [j for j in range(J) if j != base]
    for j in others:
        a = np.zeros((K, (J - 1) * K))
        if j > 0:
            a[:, (j - 1) * K : j * K] = np.eye(K)
        if base > 0:
            a[:, (base - 1) * K : base * K] -= np.eye(K)
        rows.append(a)
    A = np.vstack(rows)
    return others, A @ params, A @ cov @ A.T


def iia(model, alpha: float = 0.05, drop: Any = None) -> Result:
    """Hausman-McFadden test of independence of irrelevant alternatives (IIA).

    The multinomial logit assumes that the odds between two options do not
    depend on what other options exist. The test drops one option, fits the
    model on the cases that chose one of the rest, and checks whether the
    coefficients move more than chance allows.

    Parameters
    ----------
    model : fitted multinomial logit (from :func:`multinomial` or ``smf.mnlogit``)
    alpha : float, default 0.05
    drop : optional
        The option to drop. By default each option is dropped in turn and
        the clearest result is reported.

    Returns
    -------
    Result
        ``details["tests"]`` holds one test per dropped option.

    Notes
    -----
    Hausman and McFadden (1984). The statistic matches R's
    ``mlogit::hmftest``. When the dropped option is the base, the full model
    is re-expressed against another base first, so the comparison uses the
    same coefficients (R's ``hmftest`` compares mismatched ones in that case).
    The statistic can come out negative in small samples; that result is
    reported as unclear.
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    inner, y, X, labels = _mnlogit_parts(model)
    J = int(inner.J)
    K = X.shape[1]
    if J < 3:
        raise ValueError("The IIA test needs at least 3 options.")
    params = np.asarray(model.params, dtype=float).T.ravel()
    cov = np.asarray(model.cov_params(), dtype=float)
    if drop is None:
        targets = list(range(J))
    else:
        if str(drop) not in labels:
            raise ValueError(f"drop={drop!r} is not one of the options: {labels}.")
        targets = [labels.index(str(drop))]
    tests = []
    for k in targets:
        keep = y != k
        kept = [j for j in range(J) if j != k]
        base = kept[0]
        y_sub = np.searchsorted(kept, y[keep])
        try:
            sub = sm.MNLogit(y_sub, X[keep]).fit(method="newton", disp=0, maxiter=200)
        except np.linalg.LinAlgError as err:
            raise ValueError(f"The model without {labels[k]} could not be fitted: {err}") from err
        sub_params = np.asarray(sub.params, dtype=float).T.ravel()
        sub_cov = np.asarray(sub.cov_params(), dtype=float)
        others, full_b, full_v = _relative_to(params, cov, K, J, base)
        idx = [i for i, j in enumerate(others) if j != k]
        sel = np.concatenate([np.arange(i * K, (i + 1) * K) for i in idx])
        d = sub_params - full_b[sel]
        v = sub_cov - full_v[np.ix_(sel, sel)]
        try:
            stat = float(d @ np.linalg.solve(v, d))
        except np.linalg.LinAlgError:
            stat = float(d @ np.linalg.pinv(v) @ d)
        df = int(sel.size)
        p = float(stats.chi2.sf(stat, df)) if stat >= 0 else None
        tests.append({"dropped": labels[k], "chi2": stat, "df": df, "p_value": p})
    usable = [t for t in tests if t["p_value"] is not None]
    worst = min(usable, key=lambda t: t["p_value"]) if usable else tests[0]
    flagged = [t for t in usable if t["p_value"] < alpha]
    if flagged:
        outcome, problem = "problem", True
    elif usable:
        outcome, problem = "ok", False
    else:
        outcome, problem = "unclear", None
    return make_result(
        _IIA,
        outcome,
        params={
            "p": p_phrase(worst["p_value"]) if worst["p_value"] is not None else "no p-value",
            "alpha": f"{alpha:g}",
            "worst": str(worst["dropped"]),
        },
        statistic=worst["chi2"],
        p_value=worst["p_value"],
        alpha=alpha,
        problem=problem,
        statistic_name="chi-squared",
        details={"tests": tests, "dropped": worst["dropped"], "df": worst["df"]},
    )


# ---------------------------------------------------------------------------------------------
# Reading the models (used by plainmetrics.explain)
# ---------------------------------------------------------------------------------------------


def _n(x, digits=3):
    return format_number(x, digits)


def _evidence(p, alpha):
    if p is None or not np.isfinite(p):
        return ("", ""), None
    if p < alpha:
        return (
            (
                f" The evidence that it is not zero is clear ({p_phrase(p)}).",
                f" Bukti bahwa efeknya tidak nol cukup jelas ({p_phrase(p)}).",
            ),
            True,
        )
    return (
        (
            f" The evidence is not clear: zero is still a plausible value ({p_phrase(p)}).",
            f" Buktinya belum jelas: nol masih merupakan nilai yang masuk akal ({p_phrase(p)}).",
        ),
        False,
    )


def _ci_pair(low, high, level, transform=None):
    if low is None or high is None or not (np.isfinite(low) and np.isfinite(high)):
        return ("", "")
    if transform is not None:
        low, high = transform(low), transform(high)
    return (
        f" ({level}% confidence interval {_n(low)} to {_n(high)})",
        f" (selang kepercayaan {level}% {_n(low)} sampai {_n(high)})",
    )


def read_ordered(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of an ordered logit or probit, in both languages."""
    from ._fitting import average_effects, dummy_columns, pseudo_r2_lines

    inner, y, X, names = _ordered_parts(model)
    params = np.asarray(model.params, dtype=float)
    bse = np.asarray(model.bse, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    K = X.shape[1]
    level = int(round((1 - alpha) * 100))
    logit = "logistic" in type(inner.distr).__name__
    y_name = str(inner.endog_names)
    labels = [str(c) for c in getattr(inner, "labels", range(int(y.max()) + 1))]
    J = len(labels)
    cuts = np.asarray(inner.transform_threshold_params(params), dtype=float)[1:-1]

    def predict(Xn):
        return inner.predict(params, exog=Xn)

    ame = average_effects(predict, X, list(range(K)))
    dummies = dummy_columns(X)
    coefs = []
    for k, name in enumerate(names):
        b = params[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        step_en = "going from 0 to 1" if dummies[k] else "each one-unit increase"
        step_id = "berubah dari 0 ke 1" if dummies[k] else "setiap kenaikan satu unit"
        top, bottom = ame[k][-1], ame[k][0]
        tail_en = (
            f" On average it makes the top category ({y_name} = {labels[-1]}) about "
            f"{_n(abs(top) * 100, 1)} percentage points {'more' if top >= 0 else 'less'} likely and the "
            f"bottom one ({labels[0]}) about {_n(abs(bottom) * 100, 1)} points "
            f"{'more' if bottom >= 0 else 'less'} likely."
        )
        tail_id = (
            f" Rata-rata, hal itu membuat kategori teratas ({y_name} = {labels[-1]}) sekitar "
            f"{_n(abs(top) * 100, 1)} poin persentase {'lebih' if top >= 0 else 'kurang'} mungkin dan kategori "
            f"terbawah ({labels[0]}) sekitar {_n(abs(bottom) * 100, 1)} poin "
            f"{'lebih' if bottom >= 0 else 'kurang'} mungkin."
        )
        if logit:
            r = float(np.exp(b))
            more_en = "higher" if r >= 1 else "lower"
            more_id = "lebih tinggi" if r >= 1 else "lebih rendah"
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
            en = (
                f"{name}: {step_en} multiplies the odds of a higher {y_name} category (rather than "
                f"this one or lower, at any cut point) by {_n(r)}, that is "
                f"{_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{tail_en}{ev_en}"
            )
            idn = (
                f"{name}: {step_id} mengalikan odds berada di kategori {y_name} yang lebih tinggi (dibanding "
                f"kategori ini atau di bawahnya, di titik potong mana pun) dengan {_n(r)}, yaitu "
                f"{_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{tail_id}{ev_id}"
            )
            effect, effect_name = r, "cumulative odds ratio"
        else:
            dir_en = "up" if b >= 0 else "down"
            dir_id = "naik" if b >= 0 else "turun"
            en = (
                f"{name}: {step_en} moves the hidden score behind {y_name} {dir_en} by {_n(abs(b))} "
                f"standard deviations (probit coefficient).{tail_en}{ev_en}"
            )
            idn = (
                f"{name}: {step_id} menggeser skor tersembunyi di balik {y_name} {dir_id} sebesar "
                f"{_n(abs(b))} simpangan baku (koefisien probit).{tail_id}{ev_id}"
            )
            effect, effect_name = float(top), "average marginal effect on the top category"
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": effect,
                "effect_name": effect_name,
                "details": {
                    "std_error": float(bse[k]),
                    "average_marginal_effects": {labels[j]: float(ame[k][j]) for j in range(J)},
                },
            }
        )
    fit, _ = pseudo_r2_lines(float(model.llf), float(model.llnull), K, alpha)
    cut_text = ", ".join(f"{labels[j]}|{labels[j + 1]} = {_n(c)}" for j, c in enumerate(cuts))
    fit.append(
        (
            f"The cut points on the hidden scale are {cut_text}. They mark where one category ends and the "
            "next begins; you rarely need to interpret them.",
            f"Titik potong pada skala tersembunyi adalah {cut_text}. Titik itu menandai di mana satu kategori "
            "berakhir dan kategori berikutnya dimulai; biasanya tidak perlu ditafsirkan.",
        )
    )
    probs = np.asarray(predict(X))
    acc = float(np.mean(probs.argmax(axis=1) == y))
    base = float(np.max(np.bincount(y, minlength=J)) / y.size)
    fit.append(
        (
            f"The model's top pick is right for {_n(acc * 100, 0)}% of cases. Always guessing the most common "
            f"category would be right for {_n(base * 100, 0)}%.",
            f"Kategori yang paling mungkin tepat untuk {_n(acc * 100, 0)}% kasus, dibanding "
            f"{_n(base * 100, 0)}% bila selalu menebak kategori yang paling umum.",
        )
    )
    counts = np.bincount(y, minlength=J)
    small = [labels[j] for j in range(J) if counts[j] < max(10, 0.05 * y.size)]
    if logit:
        name_pair = ("Ordered logit (proportional odds model)", "Logit berurutan (model proportional odds)")
        reading = (
            "An odds ratio above 1 means a higher category is more likely; below 1, a lower one. The same "
            "ratio applies at every cut point; the Brant test below checks that. Percentage points show how "
            "much the chance of the top and bottom categories moves, averaged over the cases in your data.",
            "Odds ratio di atas 1 berarti kategori yang lebih tinggi lebih mungkin; di bawah 1, kategori yang "
            "lebih rendah. Rasio yang sama berlaku di setiap titik potong; uji Brant di bawah memeriksanya. Poin "
            "persentase menunjukkan seberapa besar peluang kategori teratas dan terbawah bergeser, dirata-rata "
            "atas kasus di data Anda.",
        )
    else:
        name_pair = ("Ordered probit", "Probit berurutan")
        reading = (
            "Probit coefficients move a hidden score measured in standard deviations, so the percentage-point "
            "changes in the chance of the top and bottom categories are the easier reading.",
            "Koefisien probit menggeser skor tersembunyi yang diukur dalam simpangan baku, jadi perubahan poin "
            "persentase pada peluang kategori teratas dan terbawah lebih mudah dibaca.",
        )
    about = (
        f"Models an outcome with ordered categories ({', '.join(labels)}). Each predictor shifts a hidden "
        "score up or down, and cut points split that score into the categories.",
        f"Memodelkan hasil dengan kategori berurutan ({', '.join(labels)}). Setiap prediktor menggeser skor "
        "tersembunyi naik atau turun, dan titik potong membagi skor itu menjadi kategori.",
    )
    notes = []
    if small:
        notes.append(
            (
                f"Some categories have few cases ({', '.join(small)}). Estimates for the cut points next to "
                "them are imprecise; think about merging them with a neighbour.",
                f"Beberapa kategori hanya punya sedikit kasus ({', '.join(small)}). Estimasi titik potong di "
                "dekatnya kurang presisi; pertimbangkan menggabungkannya dengan kategori tetangga.",
            )
        )
    return {
        "name": name_pair,
        "about": about,
        "reading": reading,
        "fit": fit,
        "coefficients": coefs,
        "notes": notes,
        "details": {"cut_points": {f"{labels[j]}|{labels[j + 1]}": float(c) for j, c in enumerate(cuts)}},
    }


def read_multinomial(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a multinomial logit, in both languages."""
    from ._fitting import pseudo_r2_lines

    inner, y, X, labels = _mnlogit_parts(model)
    J = int(inner.J)
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float).reshape(J - 1, len(names), 2)
    level = int(round((1 - alpha) * 100))
    str(inner.endog_names)
    base = labels[0]
    const = {"const", "Intercept", "intercept"}
    preds = [(k, n) for k, n in enumerate(names) if n not in const]
    try:
        me = model.get_margeff(at="overall", method="dydx", dummy=True)
        ame = np.asarray(me.margeff, dtype=float)
    except Exception:  # noqa: BLE001 - statsmodels can fail on odd designs
        ame = None
    coefs = []
    for i, (k, name) in enumerate(preds):
        for j in range(1, J):
            b = params[k, j - 1]
            p = pvals[k, j - 1]
            r = float(np.exp(b))
            (ev_en, ev_id), clear = _evidence(p, alpha)
            ci_en, ci_id = _ci_pair(ci[j - 1, k, 0], ci[j - 1, k, 1], level, np.exp)
            more_en = "higher" if r >= 1 else "lower"
            more_id = "lebih tinggi" if r >= 1 else "lebih rendah"
            en = (
                f"{name} ({labels[j]} vs {base}): each one-unit increase multiplies the odds of choosing "
                f"{labels[j]} rather than {base} by {_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% "
                f"{more_en}{ci_en}.{ev_en}"
            )
            idn = (
                f"{name} ({labels[j]} vs {base}): setiap kenaikan satu unit mengalikan odds memilih "
                f"{labels[j]} dibanding {base} dengan {_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% "
                f"{more_id}{ci_id}.{ev_id}"
            )
            coefs.append(
                {
                    "name": f"{name} ({labels[j]} vs {base})",
                    "estimate": float(b),
                    "low": float(ci[j - 1, k, 0]),
                    "high": float(ci[j - 1, k, 1]),
                    "p_value": float(p),
                    "clear": clear,
                    "sentence": (en, idn),
                    "effect": r,
                    "effect_name": "relative risk ratio",
                    "details": {"predictor": name, "option": labels[j], "base": base},
                }
            )
        if ame is not None and ame.shape == (len(preds), J):
            parts = ", ".join(
                f"{labels[j]} {'+' if ame[i, j] >= 0 else '-'}{_n(abs(ame[i, j]) * 100, 1)}" for j in range(J)
            )
            coefs.append(
                {
                    "name": f"{name} (all options)",
                    "estimate": float("nan"),
                    "low": None,
                    "high": None,
                    "p_value": None,
                    "clear": None,
                    "sentence": (
                        f"{name} (all options): on average, each one-unit increase changes the chance of each "
                        f"option by {parts} percentage points. The changes add up to zero.",
                        f"{name} (semua pilihan): rata-rata, setiap kenaikan satu unit mengubah peluang tiap "
                        f"pilihan sebesar {parts} poin persentase. Jumlah perubahannya nol.",
                    ),
                    "effect": None,
                    "effect_name": "average marginal effects",
                    "details": {"average_marginal_effects": {labels[j]: float(ame[i, j]) for j in range(J)}},
                }
            )
    fit, _ = pseudo_r2_lines(float(model.llf), float(model.llnull), int(model.df_model), alpha)
    probs = np.asarray(model.predict(), dtype=float)
    acc = float(np.mean(probs.argmax(axis=1) == y))
    share = float(np.max(np.bincount(y, minlength=J)) / y.size)
    fit.append(
        (
            f"The most likely option is the one chosen for {_n(acc * 100, 0)}% of cases, against "
            f"{_n(share * 100, 0)}% by always guessing the most common option.",
            f"Pilihan yang paling mungkin sama dengan yang dipilih pada {_n(acc * 100, 0)}% kasus, dibanding "
            f"{_n(share * 100, 0)}% bila selalu menebak pilihan yang paling umum.",
        )
    )
    return {
        "name": ("Multinomial logit", "Logit multinomial"),
        "about": (
            f"Models a choice among options with no order ({', '.join(labels)}). Every option is compared "
            f"with the base option, {base}.",
            f"Memodelkan pilihan di antara opsi tanpa urutan ({', '.join(labels)}). Setiap pilihan dibandingkan "
            f"dengan pilihan dasar, {base}.",
        ),
        "reading": (
            f"A relative risk ratio above 1 means that option becomes more likely compared with {base}; below 1, "
            "less likely. Because each ratio is against the base, the percentage-point changes for all options "
            "are often the clearer summary. Use pm.multinomial(..., base=...) to compare with another option.",
            f"Relative risk ratio di atas 1 berarti pilihan itu menjadi lebih mungkin dibanding {base}; di bawah 1, "
            "kurang mungkin. Karena tiap rasio dibandingkan dengan pilihan dasar, perubahan poin persentase untuk "
            "semua pilihan sering menjadi ringkasan yang lebih jelas. Gunakan pm.multinomial(..., base=...) untuk "
            "membandingkan dengan pilihan lain.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"options": labels, "base": base},
    }


def read_conditional(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a conditional (fixed effects) logit, in both languages."""
    from ._fitting import pseudo_r2_lines

    inner = model.model
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    y_name = str(inner.endog_names)
    group = getattr(inner, "pm_group_name", "group")
    coefs = []
    for k, name in enumerate(names):
        b = params[k]
        r = float(np.exp(b))
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
        more_en = "higher" if r >= 1 else "lower"
        more_id = "lebih tinggi" if r >= 1 else "lebih rendah"
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (
                    f"{name}: within the same {group}, each one-unit increase multiplies the odds that "
                    f"{y_name} is 1 by {_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{ev_en}",
                    f"{name}: dalam {group} yang sama, setiap kenaikan satu unit mengalikan odds bahwa "
                    f"{y_name} bernilai 1 dengan {_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{ev_id}",
                ),
                "effect": r,
                "effect_name": "odds ratio",
                "details": {},
            }
        )
    llnull = float(inner.loglike(np.zeros_like(params)))
    fit, _ = pseudo_r2_lines(float(model.llf), llnull, len(names), alpha)
    groups = np.asarray(inner.groups)
    y = np.asarray(inner.endog, dtype=float)
    frame = pd.DataFrame({"g": groups, "y": y})
    per = frame.groupby("g")["y"].agg(["min", "max"])
    used = int((per["min"] != per["max"]).sum())
    total = int(per.shape[0])
    fit.append(
        (
            f"{used} of {total} groups ({group}) have both outcomes and carry the information; groups where "
            "every row has the same outcome add nothing.",
            f"{used} dari {total} kelompok ({group}) memiliki kedua hasil dan membawa informasi; kelompok yang "
            "semua barisnya punya hasil sama tidak menambah apa pun.",
        )
    )
    return {
        "name": ("Conditional logit (fixed effects logit)", "Logit kondisional (logit fixed effects)"),
        "about": (
            f"Models a yes/no outcome by comparing rows only within the same {group}: a matched set, a "
            "choice situation or a person followed over time. Anything shared by the whole group, even if "
            "you did not measure it, drops out.",
            f"Memodelkan hasil ya/tidak dengan membandingkan baris hanya di dalam {group} yang sama: satu set "
            "padanan, satu situasi pilihan, atau satu orang yang diikuti dari waktu ke waktu. Apa pun yang sama "
            "untuk seluruh kelompok, meski tidak Anda ukur, hilang dari model.",
        ),
        "reading": (
            "An odds ratio above 1 means higher odds, below 1 lower odds, compared within a group. Predictors "
            "that never change within a group cannot be estimated, and the model gives no predicted chances "
            "on its own, so it reports odds ratios only.",
            "Odds ratio di atas 1 berarti odds lebih tinggi, di bawah 1 lebih rendah, dibandingkan di dalam "
            "kelompok. Prediktor yang tidak pernah berubah di dalam kelompok tidak bisa diestimasi, dan model ini "
            "tidak memberi peluang prediksi sendiri, jadi yang dilaporkan hanya odds ratio.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"groups": total, "groups_used": used},
    }


def _checks_ordered(model, alpha, results, notes, run) -> None:
    run(results, notes, "Brant test", brant, model, alpha=alpha)


def _checks_multinomial(model, alpha, results, notes, run) -> None:
    run(results, notes, "Hausman-McFadden test", iia, model, alpha=alpha)
