"""Checks for models of a yes/no outcome: logit, probit, and GLM binomial."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._result import Result, format_number, p_phrase

_BINARY_HINT = (
    "Expected a fitted yes/no (binary) model, for example "
    "smf.logit('y ~ x', data=df).fit(), smf.probit(...).fit() or "
    "smf.glm('y ~ x', data=df, family=sm.families.Binomial()).fit(), "
    "with y coded 0 and 1."
)


def _binary_parts(model):
    """Return (y, predicted probability, linear predictor, exog, names) or raise."""
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "endog") or not hasattr(inner, "exog"):
        raise TypeError(_BINARY_HINT)
    cls = type(inner).__name__
    family = getattr(inner, "family", None)
    if cls not in ("Logit", "Probit") and not (
        cls == "GLM" and family is not None and type(family).__name__ == "Binomial"
    ):
        raise TypeError(_BINARY_HINT)
    y = np.asarray(inner.endog, dtype=float).ravel()
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError(
            "This check needs y coded as 0 and 1, one row per case. Grouped data "
            "(successes out of trials) are not supported yet."
        )
    exog = np.asarray(inner.exog, dtype=float)
    params = np.asarray(model.params, dtype=float).ravel()
    xb = exog @ params
    offset = getattr(inner, "offset", None)
    if offset is not None:
        xb = xb + np.asarray(offset, dtype=float)
    p = np.asarray(model.predict(), dtype=float).ravel()
    names = list(getattr(inner, "exog_names", [f"x{i}" for i in range(exog.shape[1])]))
    return y, p, xb, exog, names


def hosmer_lemeshow(model, groups: int = 10, alpha: float = 0.05) -> Result:
    """Hosmer-Lemeshow test: do predicted probabilities match what happened?

    Cases are sorted into groups (deciles by default) by their predicted
    probability. In each group the test compares how many "yes" outcomes
    the model expected with how many there were.

    Parameters
    ----------
    model : fitted logit, probit or GLM binomial result
    groups : int, default 10
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["table"]`` holds the observed and expected counts per group.

    Notes
    -----
    Groups are cut at quantiles of the predicted probability, as in R's
    ``ResourceSelection::hoslem.test``. When tied probabilities merge some
    cut points, fewer groups are used and the degrees of freedom are the
    number of groups minus 2. The test has low power in small samples and
    rejects for trivial gaps in very large ones (Hosmer and Lemeshow, 2013).
    """
    alpha = check_alpha(alpha)
    groups = int(groups)
    if groups < 3:
        raise ValueError("groups must be at least 3; 10 is the usual choice.")
    y, p, _, _, _ = _binary_parts(model)
    cuts = np.unique(np.quantile(p, np.linspace(0, 1, groups + 1)))
    if cuts.size < 4:
        raise ValueError(
            "The predicted probabilities take too few distinct values to form groups. "
            "This happens when every predictor is a category with few levels."
        )
    g = np.clip(np.searchsorted(cuts, p, side="left") - 1, 0, cuts.size - 2)
    rows: list[dict[str, float]] = []
    for k in range(cuts.size - 1):
        m = g == k
        if not m.any():
            continue
        rows.append(
            {
                "group": len(rows) + 1,
                "n": int(m.sum()),
                "observed_yes": float(y[m].sum()),
                "expected_yes": float(p[m].sum()),
                "observed_no": float((1 - y[m]).sum()),
                "expected_no": float((1 - p[m]).sum()),
            }
        )
    table = pd.DataFrame(rows)
    obs = table[["observed_yes", "observed_no"]].to_numpy()
    exp = table[["expected_yes", "expected_no"]].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = float(np.nansum((obs - exp) ** 2 / exp))
    n_groups = len(table)
    dof = n_groups - 2
    pval = float(stats.chi2.sf(stat, dof))
    problem = pval < alpha
    worst = table.iloc[int(np.argmax(np.abs(table.observed_yes - table.expected_yes)))]
    if problem:
        verdict = (
            f"The predicted probabilities do not match the outcomes well ({p_phrase(pval)}, below {alpha:g})."
        )
        meaning = (
            "In some groups of cases the model expects clearly more, or fewer, 'yes' outcomes than "
            f"there were. The biggest gap is in group {int(worst.group)}: "
            f"{format_number(worst.expected_yes, 1)} expected, {int(worst.observed_yes)} observed. "
            "The coefficients may still point the right way, but the probabilities the model gives "
            "are off."
        )
        next_step = (
            "Look for a missing predictor, a curve (add a squared term) or an interaction. Run "
            "pm.link_test(model) to check the model's form. With many thousands of cases this test "
            "flags tiny gaps, so also look at details['table'] before you change the model."
        )
    else:
        verdict = (
            f"No clear gap between predicted probabilities and outcomes ({p_phrase(pval)}, "
            f"not below {alpha:g})."
        )
        meaning = (
            "Across groups of cases, the number of 'yes' outcomes the model expects is close to the "
            "number observed. This is called good calibration. With a small sample the test can "
            "miss a real problem."
        )
        next_step = "No change needed for this issue."
    return Result(
        test="Hosmer-Lemeshow test (calibration)",
        checks=(
            "Whether the probabilities the model predicts match what happened. Cases are put in "
            f"{n_groups} groups by predicted probability, and the expected number of 'yes' "
            "outcomes in each group is compared with the real number."
        ),
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"groups": n_groups, "df": dof, "table": table.to_dict("records")},
        statistic_name="chi-squared",
        key="hosmer_lemeshow",
        outcome="problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}"},
    )


def link_test(model, alpha: float = 0.05) -> Result:
    """Pregibon's link test: is the model's form right?

    The model is refitted using only its own linear prediction and the square
    of that prediction. If the squared term helps, something is missing:
    a predictor, a curve, an interaction, or a different link.

    Parameters
    ----------
    model : fitted logit, probit or GLM binomial result
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    This is the test Stata calls ``linktest`` (Pregibon, 1980; Tukey, 1949).
    The statistic is the z value of the squared term.
    """
    alpha = check_alpha(alpha)
    import statsmodels.api as sm

    y, _, xb, _, _ = _binary_parts(model)
    inner = model.model
    X = np.column_stack([np.ones_like(xb), xb, xb**2])
    cls = type(inner).__name__
    if cls == "Logit":
        refit = sm.Logit(y, X).fit(disp=0, maxiter=200)
    elif cls == "Probit":
        refit = sm.Probit(y, X).fit(disp=0, maxiter=200)
    else:
        refit = sm.GLM(y, X, family=inner.family).fit()
    z = float(np.asarray(refit.tvalues)[2])
    pval = float(np.asarray(refit.pvalues)[2])
    problem = pval < alpha
    if problem:
        verdict = (
            f"The model's form looks wrong: the squared prediction still adds information "
            f"({p_phrase(pval)}, below {alpha:g})."
        )
        meaning = (
            "The model is missing something that matters for the outcome. Common causes are a "
            "left-out predictor, an effect that curves instead of rising steadily, or an "
            "interaction between predictors. Coefficients from a wrong form can be misleading."
        )
        next_step = (
            "Try adding squared terms for continuous predictors, for example I(age**2), or "
            "interactions you have reasons to expect, then run the test again."
        )
    else:
        verdict = f"No clear sign that the model's form is wrong ({p_phrase(pval)}, not below {alpha:g})."
        meaning = (
            "Once the model's own prediction is used, its square adds nothing clear. That suggests "
            "the predictors enter in a reasonable way. It cannot rule out a missing predictor that "
            "is unrelated to the ones you have."
        )
        next_step = "No change needed for this issue."
    return Result(
        test="Link test (model form)",
        checks=(
            "Whether the model has the right form. It refits the model on its own prediction and the "
            "square of that prediction. If the square helps, the model is missing something."
        ),
        statistic=z,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={
            "hat_coef": float(np.asarray(refit.params)[1]),
            "hatsq_coef": float(np.asarray(refit.params)[2]),
        },
        statistic_name="z",
        key="link_test",
        outcome="problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}"},
    )


def _auc(y, p):
    """Area under the ROC curve via the rank (Mann-Whitney) formula; ties count half."""
    ranks = stats.rankdata(p)
    n1 = float(y.sum())
    n0 = float(y.size - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def classification(model, threshold: float = 0.5) -> Result:
    """How well the model tells "yes" cases from "no" cases.

    Reports the area under the ROC curve (AUC, also called the c-statistic)
    and, at the chosen threshold, accuracy, sensitivity and specificity,
    next to what you would get by always guessing the more common outcome.

    Parameters
    ----------
    model : fitted logit, probit or GLM binomial result
    threshold : float, default 0.5
        Predicted probability above which a case is classed as "yes".

    Returns
    -------
    Result

    Notes
    -----
    The verdict uses the rule of thumb in Hosmer and Lemeshow (2013): an AUC
    of 0.5 is no better than chance, 0.7 to 0.8 is acceptable, 0.8 to 0.9 is
    excellent and 0.9 or more is outstanding. A model can be weak at
    prediction and still answer a research question about one effect well.
    """
    threshold = float(threshold)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1, for example 0.5.")
    y, p, _, _, _ = _binary_parts(model)
    if y.min() == y.max():
        raise ValueError("Every outcome is the same, so there is nothing to tell apart.")
    auc = _auc(y, p)
    pred = (p > threshold).astype(float)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    accuracy = (tp + tn) / y.size
    sensitivity = tp / y.sum()
    specificity = tn / (y.size - y.sum())
    base = max(y.mean(), 1 - y.mean())
    if auc >= 0.9:
        grade = "outstanding"
    elif auc >= 0.8:
        grade = "excellent"
    elif auc >= 0.7:
        grade = "acceptable"
    elif auc > 0.6:
        grade = "poor"
    else:
        grade = "little better than chance"
    problem = auc < 0.7
    verdict = (
        f"The model's ability to tell 'yes' from 'no' cases is {grade} "
        f"(AUC = {format_number(auc, 2)}, rule of thumb: 0.7 or more is acceptable)."
    )
    gain = accuracy - base
    meaning = (
        f"If you pick one 'yes' case and one 'no' case at random, the model gives the 'yes' case the "
        f"higher probability {format_number(auc * 100, 0)}% of the time; 50% would be a coin toss. "
        f"At a cut-off of {threshold:g} it classifies {format_number(accuracy * 100, 0)}% of cases "
        f"correctly, against {format_number(base * 100, 0)}% by always guessing the more common "
        f"outcome. It catches {format_number(sensitivity * 100, 0)}% of the 'yes' cases and "
        f"{format_number(specificity * 100, 0)}% of the 'no' cases."
    )
    if problem:
        next_step = (
            "If your goal is prediction, look for stronger predictors. If your goal is to estimate "
            "one effect, a modest AUC is common and not by itself a fault; report it and focus on "
            "the coefficient and the other checks."
        )
    else:
        next_step = (
            "Report the AUC. If one type of mistake costs more than the other, choose the cut-off to "
            "suit that, not 0.5 by default."
        )
    if gain <= 0 and not problem:
        next_step += (
            " Accuracy does not beat always guessing the common outcome here, which is normal when "
            "one outcome is rare; the AUC is the better guide."
        )
    grade_id = {
        "outstanding": "sangat istimewa",
        "excellent": "sangat baik",
        "acceptable": "cukup",
        "poor": "lemah",
        "little better than chance": "hampir tidak lebih baik dari tebakan acak",
    }[grade]
    text_id = {
        "checks": (
            "Seberapa baik model memisahkan kasus yang hasilnya 'ya' dari kasus yang hasilnya 'tidak'. "
            "Angka utamanya AUC: peluang bahwa satu kasus 'ya' yang diambil acak mendapat peluang prediksi "
            "lebih tinggi daripada satu kasus 'tidak' yang diambil acak."
        ),
        "verdict": (
            f"Kemampuan model membedakan kasus 'ya' dari 'tidak' {grade_id} "
            f"(AUC = {format_number(auc, 2)}, aturan praktis: 0.7 atau lebih sudah cukup)."
        ),
        "meaning": (
            f"Jika Anda mengambil satu kasus 'ya' dan satu kasus 'tidak' secara acak, model memberi peluang "
            f"lebih tinggi pada kasus 'ya' dalam {format_number(auc * 100, 0)}% kesempatan; 50% sama dengan "
            f"lempar koin. Dengan batas {threshold:g}, model mengelompokkan {format_number(accuracy * 100, 0)}% "
            f"kasus dengan benar, dibanding {format_number(base * 100, 0)}% bila selalu menebak hasil yang "
            f"paling sering. Model menangkap {format_number(sensitivity * 100, 0)}% kasus 'ya' dan "
            f"{format_number(specificity * 100, 0)}% kasus 'tidak'."
        ),
        "next_step": (
            "Jika tujuan Anda prediksi, cari prediktor yang lebih kuat. Jika tujuan Anda mengestimasi satu "
            "efek, AUC yang sedang itu biasa dan bukan kesalahan; laporkan saja dan fokus pada koefisien serta "
            "pemeriksaan lain."
            if problem
            else "Laporkan AUC-nya. Jika satu jenis kesalahan lebih mahal daripada yang lain, pilih batas yang "
            "sesuai dengan itu, jangan otomatis 0.5."
        ),
    }
    if gain <= 0 and not problem:
        text_id["next_step"] += (
            " Akurasinya tidak mengalahkan tebakan hasil yang paling sering, dan itu wajar bila satu hasil "
            "jarang terjadi; AUC adalah panduan yang lebih baik."
        )
    return Result(
        test="Classification and AUC (discrimination)",
        checks=(
            "How well the model separates cases that ended up 'yes' from cases that ended up 'no'. "
            "The main number is the AUC, the chance that a random 'yes' case gets a higher "
            "predicted probability than a random 'no' case."
        ),
        statistic=auc,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={
            "auc": auc,
            "threshold": threshold,
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "base_rate_accuracy": base,
            "grade": grade,
        },
        statistic_name="AUC",
        key="classification",
        outcome="problem" if problem else "ok",
        params={"auc": format_number(auc, 2), "grade": grade, "_text": {"id": text_id}},
    )


def separation(model, tol: float = 1e-6) -> Result:
    """Check for (quasi-)complete separation in a yes/no model.

    Separation means some predictor, or mix of predictors, predicts the
    outcome perfectly for some cases. The maximum likelihood estimate then
    runs off toward infinity, and the coefficients and standard errors are
    not meaningful.

    Parameters
    ----------
    model : fitted logit, probit or GLM binomial result
    tol : float, default 1e-6
        Predicted probabilities closer than this to 0 or 1 count as perfect.

    Returns
    -------
    Result
        ``details["predictors"]`` lists 0/1 predictors that perfectly split
        the outcome for one of their values; ``details["perfect_cases"]``
        counts cases predicted with certainty.
    """
    y, p, _, exog, names = _binary_parts(model)
    flagged = []
    for j, name in enumerate(names):
        col = exog[:, j]
        vals = np.unique(col)
        if vals.size != 2:
            continue
        for v in vals:
            m = col == v
            if y[m].min() == y[m].max():
                flagged.append(f"{name} = {format_number(v, 0)} (all {int(y[m][0])})")
                break
    perfect = int(((p < tol) | (p > 1 - tol)).sum())
    problem = bool(flagged) or perfect > 0
    if problem:
        bits = []
        if flagged:
            bits.append(
                "these 0/1 predictors give the same outcome for every case at one value: "
                + "; ".join(flagged)
            )
        if perfect:
            bits.append(
                f"{perfect} case{'s are' if perfect != 1 else ' is'} predicted with certainty (probability 0 or 1)"
            )
        verdict = "There are signs of separation: " + ", and ".join(bits) + "."
        meaning = (
            "When a predictor splits the outcome perfectly, the best-fitting coefficient is "
            "infinitely large. The software stops at some large number, and its standard error and "
            "p-value mean nothing. Other coefficients can be distorted too."
        )
        next_step = (
            "Do not report these coefficients as they are. Options: merge rare categories, drop the "
            "perfectly predicting predictor and say so, or fit a penalised (Firth) logit, which gives "
            "finite estimates. In R that is the logistf package; in Python, an L2-penalised fit is a "
            "practical stand-in."
        )
    else:
        verdict = "No sign of separation: no predictor splits the outcome perfectly."
        meaning = "The model can settle on a sensible value and standard error for each coefficient."
        next_step = "No change needed for this issue."
    text_id = {
        "checks": (
            "Apakah ada prediktor yang memprediksi hasil dengan sempurna untuk sekelompok kasus. Jika ada, "
            "model tidak bisa menemukan koefisien yang terhingga."
        )
    }
    if problem:
        bits_id = []
        if flagged:
            bits_id.append(
                "prediktor 0/1 berikut memberi hasil yang sama untuk semua kasus pada satu nilainya: "
                + "; ".join(f.replace("(all ", "(semua ") for f in flagged)
            )
        if perfect:
            bits_id.append(f"{perfect} kasus diprediksi dengan pasti (peluang 0 atau 1)")
        text_id["verdict"] = "Ada tanda separasi: " + ", dan ".join(bits_id) + "."
        text_id["meaning"] = (
            "Bila sebuah prediktor membagi hasil dengan sempurna, koefisien terbaiknya tak hingga besarnya. "
            "Software berhenti di suatu angka besar, dan standard error serta p-value-nya tidak berarti apa-apa. "
            "Koefisien lain juga bisa terdistorsi."
        )
        text_id["next_step"] = (
            "Jangan laporkan koefisien ini apa adanya. Pilihannya: gabungkan kategori yang jarang, keluarkan "
            "prediktor yang memprediksi sempurna dan sebutkan hal itu, atau pakai logit berpenalti (Firth) yang "
            "memberi estimasi terhingga. Di R itu paket logistf; di Python, estimasi berpenalti L2 bisa menjadi "
            "pengganti yang praktis."
        )
    else:
        text_id["verdict"] = (
            "Tidak ada tanda separasi: tidak ada prediktor yang membagi hasil dengan sempurna."
        )
        text_id["meaning"] = (
            "Model bisa menemukan nilai dan standard error yang masuk akal untuk setiap koefisien."
        )
        text_id["next_step"] = "Tidak perlu perubahan untuk masalah ini."
    return Result(
        test="Separation check (perfect prediction)",
        checks=(
            "Whether some predictor predicts the outcome perfectly for a group of cases. If it does, "
            "the model cannot settle on a finite coefficient."
        ),
        statistic=None,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"predictors": flagged, "perfect_cases": perfect, "tol": tol},
        key="separation",
        outcome="problem" if problem else "ok",
        params={"_text": {"id": text_id}},
    )
