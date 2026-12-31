"""Decision advisor: weigh mixed or conflicting check results and say what to do.

Checks often disagree. Two normality tests say "fine" and one says "not
fine". Only two of five predictors have a high VIF. ADF says a series is
steady and KPSS says it wanders. :func:`advise` weighs all the results
together, family by family, and for each one explains the options (A, B,
C...), when each fits, what it gains and what it costs, which one suits these
data and why, with the textbook or article the advice comes from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._advice_core import Decision, DecisionReport, Msg, and_list, join
from ._advice_core import option as _opt
from ._advice_designs import register as _register_designs
from ._advice_ts import register as _register_ts
from ._compat import check_alpha
from ._result import Report, Result, format_number, p_phrase

M = Msg

GOALS = ("explain", "predict")

_NORMALITY_KEYS = {
    "jarque_bera",
    "shapiro_wilk",
    "anderson_darling",
    "lilliefors",
    "dagostino",
    "shapiro_francia",
}
#: Normality tests that power studies rank highest (Razali & Wah, 2011; Yap & Sim, 2011).
_STRONG_NORMALITY = {"shapiro_wilk", "shapiro_francia", "anderson_darling"}

_KEY_FAMILY = {
    "vif": "multicollinearity",
    "heteroskedasticity": "heteroskedasticity",
    "goldfeld_quandt": "heteroskedasticity",
    "durbin_watson": "autocorrelation",
    "breusch_godfrey": "autocorrelation",
    "ljung_box": "autocorrelation",
    "reset": "functional_form",
    "influence": "influence",
    "hosmer_lemeshow": "binary",
    "link_test": "binary",
    "classification": "binary",
    "separation": "binary",
    "overdispersion": "count",
    "excess_zeros": "count",
    "hausman": "panel",
    "poolability": "panel",
    "adf": "stationarity",
    "kpss": "stationarity",
    "engle_granger": "cointegration",
    "rhat": "bayes_sampling",
    "ess": "bayes_sampling",
    "divergences": "bayes_sampling",
    "energy": "bayes_sampling",
    "tree_depth": "bayes_sampling",
    "ppc": "bayes_fit",
    "loo": "bayes_fit",
    **dict.fromkeys(_NORMALITY_KEYS, "normality"),
}

_NAME_FAMILY = {
    "Johansen test": "cointegration",
    "First-stage F test": "iv",
    "Sargan test": "iv",
    "Wu-Hausman test": "iv",
    "White test": "heteroskedasticity",
    "Breusch-Pagan test": "heteroskedasticity",
    "Goldfeld-Quandt test": "heteroskedasticity",
}

#: The order decisions are shown in: problems with the model's form come first,
#: because fixing them can change the other checks.
ORDER = [
    "functional_form",
    "multicollinearity",
    "influence",
    "heteroskedasticity",
    "autocorrelation",
    "normality",
    "binary",
    "count",
    "panel",
    "iv",
    "stationarity",
    "cointegration",
    "bayes_sampling",
    "bayes_fit",
]


def family_of(result: Result) -> str | None:
    """Which family of checks a result belongs to, or None (for example Granger causality)."""
    from ._methods_core import ADVICE_KEYS

    if result.key in ADVICE_KEYS:
        return ADVICE_KEYS[result.key]
    if result.key in _KEY_FAMILY:
        return _KEY_FAMILY[result.key]
    for prefix, fam in _NAME_FAMILY.items():
        if result.test.startswith(prefix):
            return fam
    return None


@dataclass
class _Ctx:
    model: Any = None
    kind: str = ""
    n: int | None = None
    alpha: float = 0.05
    goal: str = "explain"
    time_series: bool = False
    flags: dict[str, bool] = field(default_factory=dict)
    groups: dict[str, list[Result]] = field(default_factory=dict)

    # -- facts about the model, when there is one ------------------------------------------------
    @property
    def formula(self) -> str | None:
        f = getattr(getattr(self.model, "model", None), "formula", None)
        return f if isinstance(f, str) else None

    @property
    def y(self) -> np.ndarray | None:
        endog = getattr(getattr(self.model, "model", None), "endog", None)
        if endog is None:
            return None
        y = np.asarray(endog, dtype=float).ravel()
        return y[np.isfinite(y)]

    @property
    def y_name(self) -> str:
        name = getattr(getattr(self.model, "model", None), "endog_names", None)
        return str(name) if name else "y"

    @property
    def y_positive(self) -> bool:
        y = self.y
        return bool(y is not None and y.size and np.all(y > 0))

    @property
    def resid_skew(self) -> float | None:
        resid = getattr(self.model, "resid", None)
        if resid is None:
            return None
        from scipy import stats

        r = np.asarray(resid, dtype=float).ravel()
        r = r[np.isfinite(r)]
        return float(stats.skew(r)) if r.size >= 3 else None

    @property
    def y_skew(self) -> float | None:
        y = self.y
        if y is None or y.size < 3:
            return None
        from scipy import stats

        return float(stats.skew(y))

    def flagged(self, family: str) -> bool:
        return self.flags.get(family, False)

    def code(self, call: str) -> str:
        """Code that refits the model with ``.fit(...)`` arguments, e.g. ``cov_type="HC3"``."""
        return f"model.model.fit({call})" if self.model is not None else f".fit({call})"

    def formula_with(
        self, lhs: str | None = None, add: str = "", drop: list[str] | None = None
    ) -> str | None:
        f = self.formula
        if not f or "~" not in f:
            return None
        left, right = (s.strip() for s in f.split("~", 1))
        if lhs:
            left = lhs
        terms = [t.strip() for t in right.split("+")]
        if drop:
            terms = [t for t in terms if t not in drop]
        rhs = " + ".join(terms) + (f" + {add}" if add else "")
        return f"{left} ~ {rhs}"


def _status(results: list[Result]) -> str | None:
    """'mixed', 'problem', 'unclear' or None (all fine)."""
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    if flagged and fine:
        return "mixed"
    if flagged:
        return "problem"
    if any(r.problem is None for r in results):
        return "unclear"
    return None


def _short_name(r: Result) -> str:
    return r.test.split(" (")[0].replace(" test", "").replace(" statistic", "")


def _names(results: list[Result]) -> Msg:
    return and_list([_short_name(r) for r in results])


def _n_of(results: list[Result], ctx: _Ctx) -> int | None:
    if ctx.n:
        return ctx.n
    for r in results:
        n = r.details.get("nobs")
        if n:
            return int(n)
    return None


# ---------------------------------------------------------------------------------------------------
# Overlapping predictors (multicollinearity)
# ---------------------------------------------------------------------------------------------------


def _is_product_or_power(name: str) -> bool:
    return ":" in name or "**" in name or "power(" in name or "^" in name


def _base_names(name: str) -> set[str]:
    import re

    return {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", name) if t not in {"I", "np", "power"}}


def _joint_f(model, names: list[str]) -> tuple[float, float, int] | None:
    """F test that all coefficients in ``names`` are zero (as R's linearHypothesis)."""
    exog_names = list(getattr(model.model, "exog_names", []))
    idx = [exog_names.index(n) for n in names if n in exog_names]
    if len(idx) < 2:
        return None
    k = len(np.asarray(model.params))
    R = np.zeros((len(idx), k))
    for row, j in enumerate(idx):
        R[row, j] = 1.0
    res = model.f_test(R)
    return float(np.squeeze(res.fvalue)), float(np.squeeze(res.pvalue)), len(idx)


def _strongest_pair(model, names: list[str]) -> tuple[str, str, float] | None:
    exog_names = list(getattr(model.model, "exog_names", []))
    cols = [n for n in names if n in exog_names]
    if len(cols) < 2:
        return None
    X = pd.DataFrame(np.asarray(model.model.exog, dtype=float), columns=exog_names)[cols]
    corr = X.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, -1)
    i, j = np.unravel_index(int(np.nanargmax(corr)), corr.shape)
    return cols[i], cols[j], float(corr[i, j])


def _multicollinearity(results: list[Result], ctx: _Ctx) -> Decision | None:
    r = results[-1]
    values: dict[str, float] = dict(r.details.get("vif", {}))
    if not values:
        return None
    serious_at = float(r.details.get("serious_at", 10.0))
    warn_at = float(r.details.get("warn_at", 5.0))
    serious = sorted((k for k, v in values.items() if v > serious_at), key=lambda k: -values[k])
    watch = [k for k, v in values.items() if warn_at < v <= serious_at]
    fine = [k for k, v in values.items() if v <= warn_at]
    if not serious and not watch:
        return None
    status = "mixed" if serious and (fine or watch) else "problem" if serious else "watch"
    focus = serious or watch
    listed = and_list([f"{k} ({format_number(values[k], 1)})" for k in focus])
    details: dict[str, Any] = {"high_vif": focus, "fine": fine}

    model = ctx.model
    has_p = model is not None and hasattr(model, "pvalues") and hasattr(model, "f_test")
    pvals: dict[str, float] = {}
    joint = None
    pair = None
    exact = False
    if has_p:
        try:
            names = list(model.model.exog_names)[: len(model.pvalues)]
            pv = pd.Series(np.asarray(model.pvalues, dtype=float), index=names)
            pvals = {k: float(pv[k]) for k in focus if k in pv.index and np.isfinite(pv[k])}
            exog = np.asarray(model.model.exog, dtype=float)
            exact = bool(np.linalg.matrix_rank(exog) < exog.shape[1])
        except Exception:  # noqa: BLE001 - extra numbers are optional
            has_p = False
    if has_p and not exact:
        try:
            joint = _joint_f(model, focus)
        except Exception:  # noqa: BLE001
            joint = None
    if has_p:
        try:
            pair = _strongest_pair(model, focus)
        except Exception:  # noqa: BLE001
            pair = None
    if joint:
        details["joint_f"] = {"F": joint[0], "p_value": joint[1], "df": joint[2]}
    if pair:
        details["strongest_pair"] = {"a": pair[0], "b": pair[1], "correlation": pair[2]}

    infinite = any(math.isinf(values[k]) for k in serious) or exact
    products = [k for k in focus if _is_product_or_power(k)]
    centre = bool(products) and any(_base_names(p) & set(focus) for p in products)
    sig = [k for k in focus if pvals.get(k, 1.0) < ctx.alpha]
    not_sig = [k for k in focus if k in pvals and pvals[k] >= ctx.alpha]

    # What the checks say, weighed.
    parts = []
    if status == "mixed":
        parts.append(
            M(
                "The overlap is not spread across the whole model. It is high for {listed}, while {fine} "
                "{fine_verb} fine.",
                "Tumpang tindihnya tidak menyebar ke seluruh model. Nilainya tinggi untuk {listed}, sedangkan "
                "{fine} {fine_verb_id} aman.",
                listed=listed,
                fine=and_list(fine + watch) if (fine or watch) else "",
                fine_verb="is" if len(fine + watch) == 1 else "are",
                fine_verb_id="tetap",
            )
        )
        parts.append(
            M(
                "A high VIF only makes the estimates of those predictors less precise. The other predictors "
                "keep their precision (Wooldridge, 2020, Ch. 3).",
                "VIF yang tinggi hanya membuat estimasi prediktor tersebut kurang presisi. Prediktor lain tetap "
                "presisi (Wooldridge, 2020, Bab 3).",
            )
        )
    elif status == "problem":
        parts.append(
            M(
                "Every predictor overlaps strongly with the others: {listed}.",
                "Setiap prediktor sangat tumpang tindih dengan yang lain: {listed}.",
                listed=listed,
            )
        )
    else:
        parts.append(
            M(
                "There is some overlap ({listed}), but no VIF is above {cut}.",
                "Ada sedikit tumpang tindih ({listed}), tetapi tidak ada VIF di atas {cut}.",
                listed=listed,
                cut=f"{serious_at:g}",
            )
        )
    if pair:
        parts.append(
            M(
                "The strongest pair is {a} and {b} (correlation {r}).",
                "Pasangan terkuat adalah {a} dan {b} (korelasi {r}).",
                a=pair[0],
                b=pair[1],
                r=format_number(pair[2], 2),
            )
        )
    if has_p and pvals:
        if sig and not not_sig:
            parts.append(
                M(
                    "Even so, each of them still has a clear effect (p below {alpha}).",
                    "Meski begitu, masing-masing tetap punya pengaruh yang jelas (p di bawah {alpha}).",
                    alpha=f"{ctx.alpha:g}",
                )
            )
        elif not_sig:
            parts.append(
                M(
                    "{ns} {verb} not clearly different from zero on {its} own.",
                    "{ns} tidak jelas berbeda dari nol jika dilihat sendiri-sendiri.",
                    ns=and_list(not_sig),
                    verb="is" if len(not_sig) == 1 else "are",
                    its="its" if len(not_sig) == 1 else "their",
                )
            )
        if joint:
            together = joint[1] < ctx.alpha
            parts.append(
                M(
                    "Tested together, they {verb} matter (joint F = {f}, {p}).",
                    "Jika diuji bersama, mereka {verb_id} berpengaruh (F gabungan = {f}, {p}).",
                    verb="do" if together else "do not clearly",
                    verb_id="memang" if together else "tidak jelas",
                    f=format_number(joint[0], 2),
                    p=p_phrase(joint[1]),
                )
            )

    drop_var = focus[0]
    drop_formula = ctx.formula_with(drop=[drop_var])
    pair_cols = [pair[0], pair[1]] if pair else focus[:2]
    options = [
        _opt(
            "A",
            ("Keep all the predictors", "Pertahankan semua prediktor"),
            (
                "the overlapping predictors are controls, you care about prediction, or their effects are "
                "already clear.",
                "prediktor yang tumpang tindih hanyalah variabel kontrol, Anda mementingkan prediksi, atau "
                "pengaruhnya sudah jelas.",
            ),
            (
                "Nothing is left out, so no effect is wrongly given to the other predictors.",
                "Tidak ada yang dibuang, sehingga tidak ada pengaruh yang keliru dilimpahkan ke prediktor lain.",
            ),
            (
                "The overlapping estimates stay imprecise and can swing in size or sign.",
                "Estimasi yang tumpang tindih tetap kurang presisi dan bisa berubah besar atau tandanya.",
            ),
            code=(
                f"model.f_test('{' = 0, '.join(focus)} = 0')" if all(k.isidentifier() for k in focus) else ""
            ),
            writeup=(
                "Some predictors overlapped (high VIF), but they were kept because dropping one would bias the "
                "others; their joint significance was reported.",
                "Beberapa prediktor tumpang tindih (VIF tinggi), tetapi tetap dipertahankan karena membuang salah "
                "satunya akan membiaskan yang lain; signifikansi gabungannya dilaporkan.",
            ),
        ),
        _opt(
            "B",
            ("Combine them into one measure", "Gabungkan menjadi satu ukuran"),
            (
                "they measure the same idea, such as several survey items about satisfaction.",
                "semuanya mengukur gagasan yang sama, misalnya beberapa butir kuesioner tentang kepuasan.",
            ),
            (
                "One clear, precise effect instead of several unclear ones.",
                "Satu pengaruh yang jelas dan presisi, bukan beberapa yang kabur.",
            ),
            (
                "You can no longer say which part of the measure matters.",
                "Anda tidak bisa lagi mengatakan bagian mana dari ukuran itu yang berpengaruh.",
            ),
            code=(
                f"cols = {pair_cols!r}; df['combined'] = ((df[cols] - df[cols].mean()) / df[cols].std()).mean(axis=1)"
            ),
            writeup=(
                "Because the overlapping predictors measured the same idea, they were combined into one "
                "standardised average.",
                "Karena prediktor yang tumpang tindih mengukur gagasan yang sama, semuanya digabung menjadi satu "
                "rata-rata terstandar.",
            ),
        ),
        _opt(
            "C",
            ("Drop one of them", "Buang salah satunya"),
            (
                "one is redundant: theory says the others already carry its information.",
                "salah satunya berlebihan: teori menyatakan prediktor lain sudah membawa informasinya.",
            ),
            (
                "The remaining estimates become precise and easier to read.",
                "Estimasi yang tersisa menjadi presisi dan lebih mudah dibaca.",
            ),
            (
                "If the dropped predictor really affects the outcome, the others pick up its effect "
                "(omitted variable bias).",
                "Jika prediktor yang dibuang sebenarnya berpengaruh, prediktor lain ikut menyerap pengaruhnya "
                "(bias variabel yang terlewat).",
            ),
            code=(f"smf.ols({drop_formula!r}, data=df).fit()" if drop_formula else ""),
            writeup=(
                "One of the overlapping predictors was dropped because it repeated the information of the others.",
                "Salah satu prediktor yang tumpang tindih dibuang karena mengulang informasi prediktor lain.",
            ),
        ),
    ]
    if centre:
        base = sorted(set().union(*(_base_names(p) for p in products)) & set(values))[:1] or ["x"]
        options.append(
            _opt(
                "D",
                (
                    "Centre the variables before making squares or interactions",
                    "Pusatkan variabel sebelum membuat kuadrat atau interaksi",
                ),
                (
                    "the overlap comes from a square or an interaction built from the same variable.",
                    "tumpang tindih berasal dari kuadrat atau interaksi yang dibuat dari variabel yang sama.",
                ),
                (
                    "Much lower VIFs for the main terms, and coefficients that read at the average.",
                    "VIF suku utama turun jauh, dan koefisien dibaca pada nilai rata-rata.",
                ),
                (
                    "The fit, predictions and the test of the square or interaction do not change; only the "
                    "reading of the main terms does.",
                    "Kecocokan model, prediksi dan uji kuadrat atau interaksinya tidak berubah; yang berubah hanya "
                    "cara membaca suku utamanya.",
                ),
                code=f"df['{base[0]}_c'] = df['{base[0]}'] - df['{base[0]}'].mean()",
                writeup=(
                    "Variables were centred at their means before squares and interactions were formed.",
                    "Variabel dipusatkan pada rata-ratanya sebelum kuadrat dan interaksi dibentuk.",
                ),
            )
        )

    sources = ["wooldridge", "gujarati", "hair", "obrien"]
    if infinite:
        rec = "C"
        why = M(
            "An infinite VIF means one predictor is an exact mix of the others, for example all categories "
            "of a variable plus the constant. The model cannot be estimated properly until one is dropped "
            "(Gujarati & Porter, 2009, Ch. 10).",
            "VIF tak hingga berarti satu prediktor adalah campuran persis dari yang lain, misalnya semua "
            "kategori sebuah variabel ditambah konstanta. Model tidak bisa diestimasi dengan benar sampai "
            "salah satunya dibuang (Gujarati & Porter, 2009, Bab 10).",
        )
    elif centre:
        rec = "D"
        sources.append("iacobucci")
        why = M(
            "The high VIFs involve {prods}, built from the other predictors. That overlap is built into the "
            "model, not a problem with your data. Centring removes it from the main terms "
            "(Iacobucci et al., 2016).",
            "VIF yang tinggi melibatkan {prods}, yang dibuat dari prediktor lain. Tumpang tindih itu berasal "
            "dari cara model dibuat, bukan masalah data Anda. Pemusatan menghilangkannya dari suku utama "
            "(Iacobucci et al., 2016).",
            prods=and_list(products),
        )
    elif ctx.goal == "predict":
        rec = "A"
        why = M(
            "Your goal is prediction. Overlap between predictors does not harm predictions, only the "
            "precision of single coefficients (Wooldridge, 2020, Ch. 3).",
            "Tujuan Anda adalah prediksi. Tumpang tindih antarprediktor tidak merusak prediksi, hanya "
            "presisi koefisien satu per satu (Wooldridge, 2020, Bab 3).",
        )
    elif status == "watch":
        rec = "A"
        why = M(
            "No VIF is above {cut}, the level most textbooks treat as serious (Hair et al., 2019). The "
            "loss of precision is modest, and O'Brien (2007) warns against dropping variables over rules "
            "of thumb alone.",
            "Tidak ada VIF di atas {cut}, batas yang dianggap serius oleh kebanyakan buku teks (Hair et al., "
            "2019). Kehilangan presisinya kecil, dan O'Brien (2007) mengingatkan agar tidak membuang variabel "
            "hanya karena aturan praktis.",
            cut=f"{serious_at:g}",
        )
    elif has_p and pvals and not not_sig:
        rec = "A"
        why = M(
            "The overlap did not stop the model from finding clear effects, so it has done no harm here. "
            "Wooldridge (2020, Ch. 3) and O'Brien (2007) both say a high VIF alone is no reason to change "
            "the model.",
            "Tumpang tindih itu tidak menghalangi model menemukan pengaruh yang jelas, jadi tidak merugikan "
            "di sini. Wooldridge (2020, Bab 3) dan O'Brien (2007) sama-sama menyatakan VIF tinggi saja "
            "bukan alasan untuk mengubah model.",
        )
    elif joint and joint[1] < ctx.alpha:
        rec = "B"
        why = M(
            "Together these predictors clearly matter, but the model cannot tell their effects apart. "
            "That is the classic sign that they carry the same information. If they measure one idea, a "
            "combined measure gives one clear effect (Hair et al., 2019). If they are separate ideas, "
            "keep them (A) and report the joint test.",
            "Secara bersama-sama prediktor ini jelas berpengaruh, tetapi model tidak bisa memisahkan "
            "pengaruhnya. Itu tanda klasik bahwa mereka membawa informasi yang sama. Jika mengukur satu "
            "gagasan, ukuran gabungan memberi satu pengaruh yang jelas (Hair et al., 2019). Jika gagasannya "
            "berbeda, pertahankan (A) dan laporkan uji gabungannya.",
        )
    elif joint:
        rec = "C"
        why = M(
            "Even together these predictors add little, so dropping {drop}, the one with the highest VIF, "
            "loses little and makes the rest easier to read. Check theory first: if {drop} belongs in the "
            "model, keep it (A) (Wooldridge, 2020, Ch. 3).",
            "Bahkan bersama-sama prediktor ini menambah sedikit, jadi membuang {drop}, yang VIF-nya paling "
            "tinggi, hanya sedikit merugikan dan membuat sisanya lebih mudah dibaca. Periksa teori dulu: "
            "jika {drop} memang harus ada di model, pertahankan (A) (Wooldridge, 2020, Bab 3).",
            drop=drop_var,
        )
    else:
        rec = None
        why = M(
            "The right choice depends on whether the overlapping predictors measure the same idea and "
            "whether you need each effect on its own. Pass the fitted model to advise() so it can test "
            "them jointly.",
            "Pilihan yang tepat bergantung pada apakah prediktor yang tumpang tindih mengukur gagasan yang "
            "sama dan apakah Anda butuh pengaruh masing-masing. Berikan model yang sudah diestimasi ke "
            "advise() agar bisa menguji mereka bersama-sama.",
        )
    next_msg = M(
        "Choose an option, refit, and run pm.vif(model) again to see the new values.",
        "Pilih satu opsi, estimasi ulang, lalu jalankan pm.vif(model) lagi untuk melihat nilai barunya.",
    )
    return Decision(
        issue="multicollinearity",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=next_msg,
        sources=sources,
        details=details,
    )


# ---------------------------------------------------------------------------------------------------
# Bell shape (normality)
# ---------------------------------------------------------------------------------------------------


def _normality(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    n = _n_of(results, ctx) or 0
    is_model = any(r.params.get("model") for r in results) or ctx.model is not None
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    strong = [r for r in results if r.key in _STRONG_NORMALITY]
    strong_bad = [r for r in strong if r.problem is True]
    if strong:
        lean: bool | None = (
            True
            if len(strong_bad) * 2 > len(strong)
            else False
            if len(strong_bad) * 2 < len(strong)
            else None
        )
    else:
        lean = bool(flagged) if not fine else None
    skew = ctx.resid_skew if is_model else None
    if skew is None:
        skews = [float(r.details["skew"]) for r in results if r.details.get("skew") is not None]
        skew = skews[0] if skews else None
    positive = ctx.y_positive if is_model else False
    details = {"n": n, "flagged": [r.test for r in flagged], "lean": lean, "skew": skew}

    parts = []
    if status == "mixed":
        parts.append(
            M(
                "The tests disagree: {k} of {t} find a departure from a bell shape ({names}).",
                "Uji-uji tidak sepakat: {k} dari {t} menemukan penyimpangan dari bentuk lonceng ({names}).",
                k=len(flagged),
                t=len(results),
                names=_names(flagged),
            )
        )
        parts.append(
            M(
                "Each test looks at something different: Jarque-Bera only at lopsidedness and heavy tails, "
                "Lilliefors at the middle of the curve, Anderson-Darling at the tails. In power studies, "
                "Shapiro-Wilk and Anderson-Darling spot real departures most often (Razali & Wah, 2011; "
                "Yap & Sim, 2011).",
                "Setiap uji melihat hal yang berbeda: Jarque-Bera hanya kemencengan dan ekor yang tebal, "
                "Lilliefors bagian tengah kurva, Anderson-Darling bagian ekor. Dalam studi kekuatan uji, "
                "Shapiro-Wilk dan Anderson-Darling paling sering menangkap penyimpangan yang nyata (Razali & "
                "Wah, 2011; Yap & Sim, 2011).",
            )
        )
        if strong:
            say = {
                True: ("find a departure", "menemukan penyimpangan"),
                False: ("find no clear departure", "tidak menemukan penyimpangan yang jelas"),
                None: ("are split", "terbelah"),
            }[lean]
            parts.append(
                M(
                    "Here the strongest tests ({names}) {say}.",
                    "Di sini uji yang paling kuat ({names}) {say_id}.",
                    names=_names(strong),
                    say=say[0],
                    say_id=say[1],
                )
            )
        if lean is False:
            parts.append(
                M(
                    "With several tests at once, one flag can appear by chance more often than 5% of the time.",
                    "Dengan beberapa uji sekaligus, satu tanda masalah bisa muncul karena kebetulan lebih sering "
                    "dari 5%.",
                )
            )
    elif status == "problem":
        parts.append(
            M(
                "All {t} tests that ran agree that the values are not bell-shaped.",
                "Ke-{t} uji yang dijalankan sepakat bahwa nilainya tidak berbentuk lonceng.",
                t=len(results),
            )
        )
    else:
        parts.append(
            M("The tests could not give a clear answer.", "Uji-uji tidak bisa memberi jawaban yang jelas.")
        )
    if len(results) == 1:
        parts.append(
            M(
                "Only one normality test ran. Run pm.normality_tests(model) to weigh all six.",
                "Hanya satu uji normalitas yang dijalankan. Jalankan pm.normality_tests(model) untuk menimbang "
                "keenamnya.",
            )
        )
    if skew is not None:
        parts.append(
            M(
                "The lopsidedness (skew) is {s}; beyond 1 either way counts as strongly lopsided (Bulmer, 1979).",
                "Kemencengannya (skew) {s}; di luar 1 ke arah mana pun dianggap sangat menceng (Bulmer, 1979).",
                s=format_number(skew, 2),
            )
        )

    links = []
    infl_bad = ctx.flagged("influence")
    if infl_bad and is_model:
        links.append(
            M(
                "Cook's distance also flags a few influential rows. A few unusual rows are a common cause of "
                "a failed normality test, so look at them first.",
                "Jarak Cook juga menandai beberapa baris yang berpengaruh. Beberapa baris yang tidak biasa sering "
                "menjadi penyebab gagalnya uji normalitas, jadi periksa baris itu dulu.",
            )
        )
    if ctx.flagged("heteroskedasticity") and is_model:
        links.append(
            M(
                "The spread of the errors is also uneven. Robust standard errors handle that, and in large "
                "samples they do not need a bell shape either.",
                "Sebaran galat juga tidak rata. Standard error robust mengatasinya, dan pada sampel besar juga "
                "tidak memerlukan bentuk lonceng.",
            )
        )

    if is_model:
        log_formula = ctx.formula_with(lhs=f"np.log({ctx.y_name})")
        options = [
            _opt(
                "A",
                ("Keep the model and report the tests", "Pertahankan model dan laporkan ujinya"),
                (
                    "the sample has 100 or more observations, or the strongest tests find no clear departure.",
                    "sampel berisi 100 observasi atau lebih, atau uji yang paling kuat tidak menemukan "
                    "penyimpangan yang jelas.",
                ),
                (
                    "Nothing changes. Coefficients are unbiased whatever the shape, and in large samples "
                    "p-values are close to right.",
                    "Tidak ada yang berubah. Koefisien tetap tidak bias apa pun bentuknya, dan pada sampel besar "
                    "p-value mendekati benar.",
                ),
                (
                    "In a small sample with a clear departure, p-values and confidence intervals may be off.",
                    "Pada sampel kecil dengan penyimpangan yang jelas, p-value dan selang kepercayaan bisa meleset.",
                ),
                writeup=(
                    "The residuals were checked for normality; given the sample size, inference relied on the "
                    "large-sample properties of OLS.",
                    "Normalitas residual telah diperiksa; mengingat ukuran sampel, inferensi bertumpu pada sifat "
                    "OLS untuk sampel besar.",
                ),
            ),
            _opt(
                "B",
                ("Use bootstrap confidence intervals", "Gunakan selang kepercayaan bootstrap"),
                (
                    "the sample is small and there is no clear cause, such as outliers or a skewed outcome.",
                    "sampelnya kecil dan tidak ada penyebab yang jelas, seperti pencilan atau variabel terikat "
                    "yang menceng.",
                ),
                (
                    "Confidence intervals that do not need a bell shape.",
                    "Selang kepercayaan yang tidak memerlukan bentuk lonceng.",
                ),
                (
                    "More computing, and results change slightly each run unless you fix the random seed.",
                    "Butuh komputasi lebih, dan hasil sedikit berubah tiap kali dijalankan kecuali Anda "
                    "menetapkan random seed.",
                ),
                code="# resample rows 2,000 times, refit, and take the 2.5% and 97.5% points of each coefficient",
                writeup=(
                    "Because the residuals departed from normality in a small sample, bootstrap confidence "
                    "intervals were reported.",
                    "Karena residual menyimpang dari normal pada sampel kecil, selang kepercayaan bootstrap "
                    "dilaporkan.",
                ),
            ),
            _opt(
                "C",
                ("Take the log of the outcome", "Gunakan log dari variabel terikat"),
                (
                    "the outcome is always above zero and has a long right tail, like income or prices.",
                    "variabel terikat selalu di atas nol dan punya ekor kanan yang panjang, seperti pendapatan "
                    "atau harga.",
                ),
                (
                    "Often fixes the shape and uneven spread at once.",
                    "Sering memperbaiki bentuk dan sebaran yang tidak rata sekaligus.",
                ),
                (
                    "Coefficients now read as percent changes, and zeros cannot be logged.",
                    "Koefisien kini dibaca sebagai perubahan persen, dan nilai nol tidak bisa di-log.",
                ),
                code=(f"smf.ols({log_formula!r}, data=df).fit()" if log_formula else ""),
                writeup=(
                    "Because the outcome was strongly right-skewed, it was log-transformed.",
                    "Karena variabel terikat sangat menceng ke kanan, variabel itu ditransformasi log.",
                ),
                remedy="log",
            ),
            _opt(
                "D",
                (
                    "Look at the unusual rows, or use robust regression",
                    "Periksa baris yang tidak biasa, atau gunakan regresi robust",
                ),
                (
                    "a few rows stand far from the rest (Cook's distance flags them).",
                    "beberapa baris jauh dari yang lain (jarak Cook menandainya).",
                ),
                (
                    "Deals with the cause instead of the symptom.",
                    "Menangani penyebabnya, bukan gejalanya.",
                ),
                (
                    "Removing rows needs a good reason, and robust regression is less familiar to readers.",
                    "Membuang baris butuh alasan yang kuat, dan regresi robust kurang dikenal pembaca.",
                ),
                code="pm.influence(model); sm.RLM(model.model.endog, model.model.exog).fit()",
                writeup=(
                    "Because a few influential observations drove the departure from normality, results were "
                    "checked with a robust regression.",
                    "Karena beberapa observasi berpengaruh menyebabkan penyimpangan dari normal, hasil diperiksa "
                    "dengan regresi robust.",
                ),
                remedy="rlm",
            ),
        ]
        sources = ["razali_wah", "yap_sim", "lumley", "wooldridge"]
        if lean is False:
            rec = "A"
            why = M(
                "The strongest tests find no clear departure, so the flag is likely small or chance. Keep the "
                "model, report Shapiro-Wilk, and show a Q-Q plot.",
                "Uji yang paling kuat tidak menemukan penyimpangan yang jelas, jadi tanda itu kemungkinan kecil "
                "atau kebetulan. Pertahankan model, laporkan Shapiro-Wilk, dan tunjukkan plot Q-Q.",
            )
        elif infl_bad:
            rec = "D"
            sources.append("aguinis")
            why = M(
                "Influential rows are flagged too, so they are the likely cause. Check them for errors before "
                "changing the model (Aguinis et al., 2013).",
                "Baris yang berpengaruh juga ditandai, jadi kemungkinan merekalah penyebabnya. Periksa kesalahan "
                "pada baris itu sebelum mengubah model (Aguinis et al., 2013).",
            )
        elif n >= 100:
            rec = "A"
            why = M(
                "With {n} observations, OLS p-values are close to right even when the errors are not "
                "bell-shaped (Wooldridge, 2020, Ch. 5). Lumley et al. (2002) found that 'large enough' is "
                "often under 100.",
                "Dengan {n} observasi, p-value OLS mendekati benar meski galat tidak berbentuk lonceng "
                "(Wooldridge, 2020, Bab 5). Lumley et al. (2002) menemukan bahwa 'cukup besar' sering kali di "
                "bawah 100.",
                n=n,
            )
        elif positive and skew is not None and skew > 1:
            rec = "C"
            sources.append("bulmer")
            why = M(
                "The sample is small ({n}), the outcome is always positive and the errors have a long right "
                "tail (skew {s}). A log usually pulls that tail in.",
                "Sampelnya kecil ({n}), variabel terikat selalu positif dan galat punya ekor kanan yang "
                "panjang (skew {s}). Log biasanya menarik ekor itu masuk.",
                n=n,
                s=format_number(skew, 2),
            )
        else:
            rec = "B"
            sources.append("efron")
            why = M(
                "The sample is small ({n}) and there is no clear cause to fix, so use intervals that do not "
                "need a bell shape (Efron & Tibshirani, 1993).",
                "Sampelnya kecil ({n}) dan tidak ada penyebab jelas yang bisa diperbaiki, jadi gunakan selang "
                "yang tidak memerlukan bentuk lonceng (Efron & Tibshirani, 1993).",
                n=n,
            )
        title = M("Bell shape of the errors (normality)", "Bentuk lonceng galat (normalitas)")
    else:
        options = [
            _opt(
                "A",
                (
                    "Keep methods that assume a bell shape",
                    "Tetap gunakan metode yang mengasumsikan bentuk lonceng",
                ),
                (
                    "you compare averages and have 100 or more values, or the strongest tests are fine.",
                    "Anda membandingkan rata-rata dan punya 100 nilai atau lebih, atau uji yang paling kuat aman.",
                ),
                (
                    "Familiar methods, such as t-tests, that readers know.",
                    "Metode yang sudah dikenal pembaca, seperti uji t.",
                ),
                (
                    "With few values and a clear departure, p-values may be off.",
                    "Dengan sedikit nilai dan penyimpangan yang jelas, p-value bisa meleset.",
                ),
            ),
            _opt(
                "B",
                ("Use rank-based methods", "Gunakan metode berbasis peringkat"),
                (
                    "the sample is small and the shape is clearly not a bell.",
                    "sampelnya kecil dan bentuknya jelas bukan lonceng.",
                ),
                (
                    "Tests such as Mann-Whitney or Kruskal-Wallis do not need a bell shape.",
                    "Uji seperti Mann-Whitney atau Kruskal-Wallis tidak memerlukan bentuk lonceng.",
                ),
                (
                    "They compare ranks, not averages, which can be harder to explain.",
                    "Uji ini membandingkan peringkat, bukan rata-rata, yang bisa lebih sulit dijelaskan.",
                ),
            ),
            _opt(
                "C",
                ("Take the log of the variable", "Gunakan log dari variabel"),
                (
                    "the values are always above zero and have a long right tail.",
                    "nilainya selalu di atas nol dan punya ekor kanan yang panjang.",
                ),
                ("Often gives a bell shape.", "Sering menghasilkan bentuk lonceng."),
                (
                    "Results are then about the logged values, and zeros cannot be logged.",
                    "Hasilnya kemudian tentang nilai log, dan nilai nol tidak bisa di-log.",
                ),
            ),
        ]
        sources = ["razali_wah", "yap_sim", "lumley"]
        if lean is False:
            rec = "A"
            why = M(
                "The strongest tests find no clear departure, so the flag is likely small or chance.",
                "Uji yang paling kuat tidak menemukan penyimpangan yang jelas, jadi tanda itu kemungkinan kecil "
                "atau kebetulan.",
            )
        elif n >= 100:
            rec = "A"
            why = M(
                "With {n} values, averages are close to bell-shaped even when the data are not, so t-tests "
                "work well (Lumley et al., 2002).",
                "Dengan {n} nilai, rata-rata mendekati bentuk lonceng meski datanya tidak, jadi uji t tetap "
                "bekerja baik (Lumley et al., 2002).",
                n=n,
            )
        elif skew is not None and skew > 1 and all(r.details.get("all_positive", True) for r in results):
            rec = "C"
            sources.append("bulmer")
            why = M(
                "The values have a long right tail (skew {s}), which a log usually pulls in. If any value "
                "is zero or below, use B instead.",
                "Nilainya punya ekor kanan yang panjang (skew {s}), yang biasanya tertarik masuk oleh log. Jika "
                "ada nilai nol atau negatif, gunakan B.",
                s=format_number(skew, 2),
            )
        else:
            rec = "B"
            why = M(
                "The sample is small ({n}), so methods that do not need a bell shape are the safer choice.",
                "Sampelnya kecil ({n}), jadi metode yang tidak memerlukan bentuk lonceng adalah pilihan yang "
                "lebih aman.",
                n=n,
            )
        title = M("Bell shape of the data (normality)", "Bentuk lonceng data (normalitas)")
    return Decision(
        issue="normality",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=(
            M(
                "Look at a Q-Q plot (pm.plot(model)) to see where the departure is, then apply your choice.",
                "Lihat plot Q-Q (pm.plot(model)) untuk melihat letak penyimpangannya, lalu terapkan pilihan Anda.",
            )
            if is_model
            else M(
                "Draw a histogram of the values to see where the departure is, then apply your choice.",
                "Buat histogram nilainya untuk melihat letak penyimpangannya, lalu terapkan pilihan Anda.",
            )
        ),
        sources=sources,
        links=links,
        details=details,
        title_msg=title,
    )


# ---------------------------------------------------------------------------------------------------
# Uneven spread (heteroskedasticity)
# ---------------------------------------------------------------------------------------------------

_HET_ABOUT = {
    "Breusch-Pagan": M(
        "Breusch-Pagan looks for spread that rises or falls in a straight line with the predictors.",
        "Breusch-Pagan mencari sebaran yang naik atau turun secara garis lurus mengikuti prediktor.",
    ),
    "White": M(
        "White also catches curved patterns, but needs more data because it adds squares and cross-products.",
        "White juga menangkap pola melengkung, tetapi butuh data lebih banyak karena menambahkan kuadrat dan "
        "perkalian silang.",
    ),
    "Goldfeld-Quandt": M(
        "Goldfeld-Quandt compares the spread in the low and high parts of the data along one variable.",
        "Goldfeld-Quandt membandingkan sebaran pada bagian data yang rendah dan tinggi menurut satu variabel.",
    ),
}


def _heteroskedasticity(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    n = _n_of(results, ctx)
    parts = []
    if status == "mixed":
        parts.append(
            M(
                "{bad} {bad_verb} uneven spread; {ok} {ok_verb} not.",
                "{bad} menemukan sebaran yang tidak rata; {ok} tidak.",
                bad=_names(flagged),
                bad_verb="finds" if len(flagged) == 1 else "find",
                ok=_names(fine),
                ok_verb="does" if len(fine) == 1 else "do",
            )
        )
        for r in results:
            about = _HET_ABOUT.get(_short_name(r))
            if about is not None:
                parts.append(about)
    elif status == "problem":
        parts.append(
            M(
                "{all} agree that the spread of the errors is uneven.",
                "{all} sepakat bahwa sebaran galat tidak rata.",
                all=_names(results),
            )
            if len(results) > 1
            else M(
                "{one} finds that the spread of the errors is uneven.",
                "{one} menemukan bahwa sebaran galat tidak rata.",
                one=_names(results),
            )
        )
    else:
        parts.append(
            M("The tests could not give a clear answer.", "Uji-uji tidak bisa memberi jawaban yang jelas.")
        )
    parts.append(
        M(
            "Uneven spread does not bias the coefficients. It makes the usual standard errors, and so the "
            "p-values, wrong (Wooldridge, 2020, Ch. 8).",
            "Sebaran yang tidak rata tidak membiaskan koefisien. Yang keliru adalah standard error biasa, "
            "dan karena itu p-value-nya (Wooldridge, 2020, Bab 8).",
        )
    )
    both = ctx.flagged("autocorrelation") and ctx.time_series
    lag = _hac_lags(n) if n else 4
    robust_code = (
        ctx.code(f'cov_type="HAC", cov_kwds={{"maxlags": {lag}}}') if both else ctx.code('cov_type="HC3"')
    )
    log_formula = ctx.formula_with(lhs=f"np.log({ctx.y_name})")
    options = [
        _opt(
            "A",
            (
                (
                    "Use robust standard errors (Newey-West, which also handles autocorrelation)",
                    "Gunakan standard error robust (Newey-West, yang juga mengatasi autokorelasi)",
                )
                if both
                else ("Use robust standard errors (HC3)", "Gunakan standard error robust (HC3)")
            ),
            (
                "you want trustworthy p-values without changing the model. This fits almost every case.",
                "Anda ingin p-value yang bisa dipercaya tanpa mengubah model. Ini cocok untuk hampir semua kasus.",
            ),
            (
                "Valid p-values whether the spread is even or not, with the same coefficients.",
                "p-value yang sahih baik sebarannya rata maupun tidak, dengan koefisien yang sama.",
            ),
            (
                "Slightly wider confidence intervals; in very small samples they can still be a little off.",
                "Selang kepercayaan sedikit lebih lebar; pada sampel yang sangat kecil masih bisa sedikit meleset.",
            ),
            code=robust_code,
            remedy="hac" if both else "",
            writeup=(
                (
                    "Because the errors were heteroskedastic and autocorrelated, Newey-West (HAC) standard errors were used.",
                    "Karena galat bersifat heteroskedastis dan berautokorelasi, digunakan standard error Newey-West (HAC).",
                )
                if both
                else (
                    "Because the checks pointed to heteroskedasticity, HC3 robust standard errors were reported.",
                    "Karena pemeriksaan menunjukkan heteroskedastisitas, standard error robust HC3 dilaporkan.",
                )
            ),
        ),
        _opt(
            "B",
            ("Weighted least squares (WLS)", "Weighted least squares (WLS)"),
            (
                "you know how the spread grows, for example in proportion to firm size.",
                "Anda tahu bagaimana sebaran itu bertambah, misalnya sebanding dengan ukuran perusahaan.",
            ),
            (
                "More precise estimates than OLS when the weights are right.",
                "Estimasi lebih presisi daripada OLS jika bobotnya tepat.",
            ),
            (
                "Wrong weights can make things worse, and you must justify the weights.",
                "Bobot yang salah bisa memperburuk keadaan, dan Anda harus membenarkan pilihan bobotnya.",
            ),
            code="sm.WLS(model.model.endog, model.model.exog, weights=1 / w).fit()  # w: what the spread grows with",
            writeup=(
                "Weighted least squares was used, with weights inversely proportional to the error variance.",
                "Weighted least squares digunakan, dengan bobot berbanding terbalik terhadap varians galat.",
            ),
        ),
        _opt(
            "C",
            ("Take the log of the outcome", "Gunakan log dari variabel terikat"),
            (
                "the outcome is always above zero and the spread grows with its size, like spending or wages.",
                "variabel terikat selalu di atas nol dan sebarannya membesar seiring nilainya, seperti belanja "
                "atau upah.",
            ),
            (
                "Can fix the uneven spread and a curved shape at the same time.",
                "Bisa memperbaiki sebaran yang tidak rata dan bentuk yang melengkung sekaligus.",
            ),
            (
                "Coefficients now read as percent changes, and zeros cannot be logged.",
                "Koefisien kini dibaca sebagai perubahan persen, dan nilai nol tidak bisa di-log.",
            ),
            code=(f"smf.ols({log_formula!r}, data=df).fit()" if log_formula else ""),
            writeup=(
                "The outcome was log-transformed, which also stabilised the spread of the errors.",
                "Variabel terikat ditransformasi log, yang juga menstabilkan sebaran galat.",
            ),
            remedy="log",
        ),
        _opt(
            "D",
            ("Keep the usual standard errors", "Pertahankan standard error biasa"),
            (
                "only a weak test flags the problem and every other check is fine; report both tables.",
                "hanya uji yang lemah yang menandai masalah dan pemeriksaan lain aman; laporkan kedua tabel.",
            ),
            ("The simplest table.", "Tabel yang paling sederhana."),
            (
                "If the spread really is uneven, the p-values are wrong.",
                "Jika sebaran memang tidak rata, p-value-nya keliru.",
            ),
        ),
    ]
    sources = ["wooldridge", "gujarati", "long_ervin"]
    links = []
    if ctx.flagged("functional_form"):
        links.append(
            M(
                "The RESET test also says the model may be the wrong shape. A wrong shape can make the spread "
                "look uneven, so fix the shape first and run the checks again (Gujarati & Porter, 2009, Ch. 13).",
                "Uji RESET juga menyatakan bentuk model mungkin keliru. Bentuk yang keliru bisa membuat sebaran "
                "tampak tidak rata, jadi perbaiki bentuknya dulu lalu jalankan pemeriksaan lagi (Gujarati & "
                "Porter, 2009, Bab 13).",
            )
        )
    if both:
        sources.append("newey_west")
        links.append(
            M(
                "The errors are also linked over time. Newey-West (HAC) standard errors handle both problems "
                "at once (Newey & West, 1987).",
                "Galat juga saling terkait antarwaktu. Standard error Newey-West (HAC) mengatasi kedua masalah "
                "sekaligus (Newey & West, 1987).",
            )
        )
    if ctx.goal == "predict":
        links.append(
            M(
                "For prediction, uneven spread does not bias the predictions, but prediction intervals will be "
                "too narrow where the spread is large.",
                "Untuk prediksi, sebaran yang tidak rata tidak membiaskan prediksi, tetapi interval prediksi akan "
                "terlalu sempit di bagian yang sebarannya besar.",
            )
        )
    if ctx.flagged("functional_form") and ctx.y_positive:
        rec = "C"
        why = M(
            "The shape test also fails and the outcome is always positive. A log often fixes both the shape "
            "and the spread, and then robust standard errors can handle whatever is left (Wooldridge, 2020, "
            "Ch. 6 and 8).",
            "Uji bentuk juga gagal dan variabel terikat selalu positif. Log sering memperbaiki bentuk dan "
            "sebaran sekaligus, lalu standard error robust bisa menangani sisanya (Wooldridge, 2020, Bab 6 "
            "dan 8).",
        )
    else:
        rec = "A"
        extra = (
            M(
                " Long and Ervin (2000) recommend the HC3 version when n is below 250; here n is {n}.",
                " Long dan Ervin (2000) menyarankan versi HC3 bila n di bawah 250; di sini n = {n}.",
                n=n,
            )
            if (n and n < 250 and not both)
            else M("", "")
        )
        if status == "mixed":
            why = M(
                "Robust standard errors are valid whether the spread is even or not, so you lose little if the "
                "flag is wrong and gain a lot if it is right (Wooldridge, 2020, Ch. 8).{extra}",
                "Standard error robust tetap sahih baik sebarannya rata maupun tidak, jadi kerugiannya kecil "
                "bila tanda itu salah dan keuntungannya besar bila benar (Wooldridge, 2020, Bab 8).{extra}",
                extra=extra,
            )
        else:
            why = M(
                "The usual standard errors are wrong here, and robust ones fix them without changing the "
                "coefficients (Wooldridge, 2020, Ch. 8).{extra}",
                "Standard error biasa keliru di sini, dan versi robust memperbaikinya tanpa mengubah koefisien "
                "(Wooldridge, 2020, Bab 8).{extra}",
                extra=extra,
            )
    return Decision(
        issue="heteroskedasticity",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Refit with your choice and read the p-values from the new table.",
            "Estimasi ulang dengan pilihan Anda dan baca p-value dari tabel yang baru.",
        ),
        sources=sources,
        links=links,
        details={"flagged": [r.test for r in flagged], "n": n},
    )


# ---------------------------------------------------------------------------------------------------
# Errors linked over time (autocorrelation)
# ---------------------------------------------------------------------------------------------------


def _hac_lags(n: int | None) -> int:
    """Newey and West (1994) rule of thumb for HAC lags: floor(4 (n/100)^(2/9))."""
    if not n:
        return 4
    return max(1, int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def _autocorrelation(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = {r.key: r for r in results}
    lead = by.get("breusch_godfrey") or by.get("ljung_box") or by.get("durbin_watson")
    lean = None if lead is None else lead.problem
    n = _n_of(results, ctx)
    lag = _hac_lags(n)
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    parts = []
    if status == "mixed":
        parts.append(
            M(
                "{bad} {bad_verb} errors linked over time; {ok} {ok_verb} not.",
                "{bad} menemukan galat yang saling terkait antarwaktu; {ok} tidak.",
                bad=_names(flagged),
                bad_verb="finds" if len(flagged) == 1 else "find",
                ok=_names(fine),
                ok_verb="does" if len(fine) == 1 else "do",
            )
        )
        parts.append(
            M(
                "Durbin-Watson only looks one step back and uses a rough rule of thumb. Breusch-Godfrey looks "
                "several steps back, gives a p-value and stays valid when a lag of y is a predictor, so it is "
                "the one to follow (Wooldridge, 2020, Ch. 12; Gujarati & Porter, 2009, Ch. 12).",
                "Durbin-Watson hanya melihat satu langkah ke belakang dan memakai aturan praktis yang kasar. "
                "Breusch-Godfrey melihat beberapa langkah ke belakang, memberi p-value dan tetap sahih bila lag "
                "y menjadi prediktor, jadi uji inilah yang diikuti (Wooldridge, 2020, Bab 12; Gujarati & Porter, "
                "2009, Bab 12).",
            )
        )
    elif status == "problem":
        parts.append(
            M(
                "{all} agree that each error is linked to earlier ones.",
                "{all} sepakat bahwa setiap galat terkait dengan galat sebelumnya.",
                all=_names(results),
            )
            if len(results) > 1
            else M(
                "{one} finds that each error is linked to earlier ones.",
                "{one} menemukan bahwa setiap galat terkait dengan galat sebelumnya.",
                one=_names(results),
            )
        )
    else:
        parts.append(
            M("The tests could not give a clear answer.", "Uji-uji tidak bisa memberi jawaban yang jelas.")
        )
    parts.append(
        M(
            "Linked errors do not bias the coefficients when the predictors are unrelated to the errors, "
            "but the usual standard errors are too small.",
            "Galat yang saling terkait tidak membiaskan koefisien bila prediktor tidak berhubungan dengan galat, "
            "tetapi standard error biasa terlalu kecil.",
        )
    )
    options = [
        _opt(
            "A",
            ("Use Newey-West (HAC) standard errors", "Gunakan standard error Newey-West (HAC)"),
            (
                "you want valid p-values and the model already has the predictors it needs.",
                "Anda ingin p-value yang sahih dan model sudah memuat prediktor yang dibutuhkan.",
            ),
            (
                "Valid p-values with linked and uneven errors, without changing the coefficients.",
                "p-value yang sahih meski galat saling terkait dan tidak rata, tanpa mengubah koefisien.",
            ),
            M(
                "You must pick how many lags to allow; {lag} follows the Newey-West (1994) rule.",
                "Anda harus memilih berapa lag yang diizinkan; {lag} mengikuti aturan Newey-West (1994).",
                lag=lag,
            ),
            code=ctx.code(f'cov_type="HAC", cov_kwds={{"maxlags": {lag}}}'),
            writeup=(
                "Because the errors were autocorrelated, Newey-West (HAC) standard errors were used.",
                "Karena galat berautokorelasi, digunakan standard error Newey-West (HAC).",
            ),
            remedy="hac",
        ),
        _opt(
            "B",
            (
                "Add the missing dynamics (lags of y or x, trend, season)",
                "Tambahkan dinamika yang hilang (lag y atau x, tren, musim)",
            ),
            (
                "the pattern comes from something the model leaves out, such as last period's value.",
                "pola itu berasal dari sesuatu yang tidak ada di model, misalnya nilai periode sebelumnya.",
            ),
            (
                "Fixes the cause and often improves the fit and the forecasts.",
                "Memperbaiki penyebabnya dan sering memperbaiki kecocokan dan peramalan.",
            ),
            (
                "Coefficients now mean short-run effects, and you lose a row for each lag.",
                "Koefisien kini berarti pengaruh jangka pendek, dan Anda kehilangan satu baris untuk setiap lag.",
            ),
            code=(
                f"smf.ols({ctx.formula_with(add=ctx.y_name + '.shift(1)')!r}, data=df).fit()"
                if ctx.formula and ctx.y_name.isidentifier()
                else ""
            ),
            writeup=(
                "Because the errors were autocorrelated, a lag of the outcome was added to capture the dynamics.",
                "Karena galat berautokorelasi, lag variabel terikat ditambahkan untuk menangkap dinamikanya.",
            ),
        ),
        _opt(
            "C",
            (
                "Feasible GLS (Cochrane-Orcutt or Prais-Winsten)",
                "Feasible GLS (Cochrane-Orcutt atau Prais-Winsten)",
            ),
            (
                "the errors follow a simple pattern and the predictors are strictly unrelated to past and future errors.",
                "galat mengikuti pola sederhana dan prediktor sama sekali tidak berhubungan dengan galat masa lalu "
                "maupun masa depan.",
            ),
            (
                "More precise estimates than OLS when its assumptions hold.",
                "Estimasi lebih presisi daripada OLS jika asumsinya terpenuhi.",
            ),
            (
                "Biased if the predictors respond to past errors, which is common in economics.",
                "Bias jika prediktor merespons galat masa lalu, yang umum dalam ekonomi.",
            ),
            code="sm.GLSAR(model.model.endog, model.model.exog, rho=1).iterative_fit(maxiter=10)",
            writeup=(
                "Because the errors followed a first-order autoregressive pattern, the model was estimated by "
                "feasible GLS.",
                "Karena galat mengikuti pola autoregresif orde pertama, model diestimasi dengan feasible GLS.",
            ),
        ),
        _opt(
            "D",
            ("Keep the usual standard errors", "Pertahankan standard error biasa"),
            (
                "the formal test (Breusch-Godfrey) finds nothing and only the rule of thumb flags.",
                "uji formal (Breusch-Godfrey) tidak menemukan apa pun dan hanya aturan praktis yang menandai.",
            ),
            ("The simplest table.", "Tabel yang paling sederhana."),
            (
                "If the errors really are linked, the p-values look stronger than they are.",
                "Jika galat memang saling terkait, p-value tampak lebih kuat dari sebenarnya.",
            ),
        ),
    ]
    sources = ["wooldridge", "gujarati", "newey_west", "newey_west_1994"]
    links = []
    exog_names = [str(x) for x in getattr(getattr(ctx.model, "model", None), "exog_names", []) or []]
    if any(("shift(" in x or "lag" in x.lower()) for x in exog_names) and "durbin_watson" in by:
        links.append(
            M(
                "The model seems to include a lag of a variable. If it is a lag of y, Durbin-Watson is not valid; "
                "use Breusch-Godfrey.",
                "Model tampaknya memuat lag sebuah variabel. Jika itu lag y, Durbin-Watson tidak sahih; gunakan "
                "Breusch-Godfrey.",
            )
        )
    if lean is False:
        rec = "D"
        why = M(
            "The test to follow, {lead}, finds no clear link between errors. The other flag comes from a rough "
            "rule of thumb or a test meant for other uses. Many researchers still report Newey-West (A) as a "
            "check, since it costs little.",
            "Uji yang diikuti, {lead}, tidak menemukan keterkaitan yang jelas antargalat. Tanda lain berasal "
            "dari aturan praktis yang kasar atau uji untuk keperluan lain. Banyak peneliti tetap melaporkan "
            "Newey-West (A) sebagai pembanding, karena biayanya kecil.",
            lead=_short_name(lead) if lead else "",
        )
    elif ctx.flagged("functional_form"):
        rec = "B"
        links.append(
            M(
                "The RESET test also fails. Together these often mean the model leaves out its own past, "
                "such as last period's value.",
                "Uji RESET juga gagal. Bersama-sama, ini sering berarti model melewatkan masa lalunya sendiri, "
                "misalnya nilai periode sebelumnya.",
            )
        )
        why = M(
            "Both the shape test and the time checks fail, which points to missing dynamics. Adding a lag "
            "fixes the cause, not only the standard errors (Wooldridge, 2020, Ch. 12).",
            "Uji bentuk dan pemeriksaan waktu sama-sama gagal, yang menunjukkan dinamika yang hilang. Menambah "
            "lag memperbaiki penyebabnya, bukan hanya standard error-nya (Wooldridge, 2020, Bab 12).",
        )
    else:
        rec = "A"
        why = M(
            "Newey-West standard errors stay valid even when the predictors respond to past errors, which "
            "GLS does not. Wooldridge (2020, Ch. 12) calls them the safer choice for most time series.",
            "Standard error Newey-West tetap sahih meski prediktor merespons galat masa lalu, sedangkan GLS "
            "tidak. Wooldridge (2020, Bab 12) menyebutnya pilihan yang lebih aman untuk kebanyakan deret waktu.",
        )
    return Decision(
        issue="autocorrelation",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Apply your choice, then run pm.breusch_godfrey(model) on the new model.",
            "Terapkan pilihan Anda, lalu jalankan pm.breusch_godfrey(model) pada model yang baru.",
        ),
        sources=sources,
        links=links,
        details={"hac_lags": lag, "lead_test": lead.test if lead else None},
    )


# ---------------------------------------------------------------------------------------------------
# Shape of the model (RESET)
# ---------------------------------------------------------------------------------------------------


def _first_numeric_predictor(ctx: _Ctx) -> str | None:
    inner = getattr(ctx.model, "model", None)
    names = list(getattr(inner, "exog_names", []) or [])
    exog = getattr(inner, "exog", None)
    if exog is None:
        return None
    X = np.asarray(exog, dtype=float)
    for j, name in enumerate(names):
        col = X[:, j]
        if name.isidentifier() and len(np.unique(col)) > 2:
            return name
    return None


def _functional_form(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    x = _first_numeric_predictor(ctx) or "x"
    sq = ctx.formula_with(add=f"I({x}**2)")
    log_formula = ctx.formula_with(lhs=f"np.log({ctx.y_name})")
    parts = [
        M(
            "The RESET test says the model may be the wrong shape: a curve, an interaction or a missing "
            "variable that the straight-line model does not capture.",
            "Uji RESET menyatakan bentuk model mungkin keliru: ada lengkungan, interaksi atau variabel yang "
            "hilang yang tidak tertangkap oleh model garis lurus.",
        ),
        M(
            "RESET says that something is wrong, not what. A plot of the residuals against each predictor "
            "shows where (Wooldridge, 2020, Ch. 9).",
            "RESET hanya menyatakan ada yang salah, bukan apa yang salah. Plot residual terhadap tiap prediktor "
            "menunjukkan letaknya (Wooldridge, 2020, Bab 9).",
        ),
    ]
    options = [
        _opt(
            "A",
            ("Add a squared term", "Tambahkan suku kuadrat"),
            (
                "the effect of a predictor grows or fades as it gets larger, like age on income.",
                "pengaruh sebuah prediktor membesar atau melemah seiring nilainya, seperti usia terhadap "
                "pendapatan.",
            ),
            (
                "Captures a curve while keeping the outcome as it is.",
                "Menangkap lengkungan dengan variabel terikat tetap seperti semula.",
            ),
            (
                "The effect of that predictor now depends on its level, which takes more words to explain.",
                "Pengaruh prediktor itu kini bergantung pada nilainya, yang butuh penjelasan lebih panjang.",
            ),
            code=(f"smf.ols({sq!r}, data=df).fit()" if sq else ""),
            writeup=(
                "Because the RESET test pointed to a nonlinear relationship, a squared term was added.",
                "Karena uji RESET menunjukkan hubungan yang tidak linear, suku kuadrat ditambahkan.",
            ),
        ),
        _opt(
            "B",
            ("Use logs", "Gunakan log"),
            (
                "the variables are always positive and effects are better described in percent, like prices or income.",
                "variabelnya selalu positif dan pengaruhnya lebih baik dijelaskan dalam persen, seperti harga atau "
                "pendapatan.",
            ),
            (
                "Often fixes the shape and the uneven spread together.",
                "Sering memperbaiki bentuk dan sebaran yang tidak rata sekaligus.",
            ),
            (
                "Coefficients read as percent changes, and zeros cannot be logged.",
                "Koefisien dibaca sebagai perubahan persen, dan nilai nol tidak bisa di-log.",
            ),
            code=(f"smf.ols({log_formula!r}, data=df).fit()" if log_formula else ""),
            writeup=(
                "Because the RESET test pointed to a nonlinear relationship, the model was estimated in logs.",
                "Karena uji RESET menunjukkan hubungan yang tidak linear, model diestimasi dalam bentuk log.",
            ),
            remedy="log",
        ),
        _opt(
            "C",
            ("Add an interaction or a missing variable", "Tambahkan interaksi atau variabel yang hilang"),
            (
                "theory says the effect of one predictor depends on another, or an important variable is missing.",
                "teori menyatakan pengaruh satu prediktor bergantung pada prediktor lain, atau ada variabel penting "
                "yang hilang.",
            ),
            (
                "Fixes the real cause if theory points to it.",
                "Memperbaiki penyebab sebenarnya jika teori menunjukkannya.",
            ),
            (
                "Needs a reason from theory; adding terms only to pass the test is data mining.",
                "Butuh alasan dari teori; menambah suku hanya agar lolos uji adalah data mining.",
            ),
        ),
        _opt(
            "D",
            ("Keep the model and report the test", "Pertahankan model dan laporkan ujinya"),
            (
                "the sample is very large and the plots show only a slight curve.",
                "sampelnya sangat besar dan plot hanya menunjukkan lengkungan kecil.",
            ),
            ("A simpler model.", "Model yang lebih sederhana."),
            (
                "If the shape is really wrong, the coefficients can be biased.",
                "Jika bentuknya memang keliru, koefisien bisa bias.",
            ),
        ),
    ]
    both_pos = ctx.y_positive
    if ctx.flagged("heteroskedasticity") and both_pos:
        rec = "B"
        why = M(
            "The spread of the errors is also uneven and the outcome is always positive. A log model often "
            "fixes both at once (Wooldridge, 2020, Ch. 6).",
            "Sebaran galat juga tidak rata dan variabel terikat selalu positif. Model log sering memperbaiki "
            "keduanya sekaligus (Wooldridge, 2020, Bab 6).",
        )
    elif ctx.model is not None:
        rec = "A"
        why = M(
            "A curve is the most common reason RESET fails, and a squared term is the smallest change that "
            "captures one (Gujarati & Porter, 2009, Ch. 13). Plot the residuals against {x} to confirm.",
            "Lengkungan adalah alasan paling umum RESET gagal, dan suku kuadrat adalah perubahan terkecil untuk "
            "menangkapnya (Gujarati & Porter, 2009, Bab 13). Buat plot residual terhadap {x} untuk memastikan.",
            x=x,
        )
    else:
        rec = None
        why = M(
            "Which fix suits depends on where the shape goes wrong, which a residual plot shows.",
            "Perbaikan yang cocok bergantung pada letak kesalahan bentuknya, yang terlihat dari plot residual.",
        )
    return Decision(
        issue="functional_form",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Fix the shape first, then run pm.advise(model) again: other checks often change once the shape is right.",
            "Perbaiki bentuknya dulu, lalu jalankan pm.advise(model) lagi: pemeriksaan lain sering berubah setelah "
            "bentuknya benar.",
        ),
        sources=["wooldridge", "gujarati"],
        details={"predictor_for_square": x},
    )


# ---------------------------------------------------------------------------------------------------
# Influential rows (Cook's distance)
# ---------------------------------------------------------------------------------------------------


def _influence(results: list[Result], ctx: _Ctx) -> Decision | None:
    r = results[-1]
    cutoff = float(r.details.get("cutoff", 1.0))
    worst = float(r.statistic) if r.statistic is not None else 0.0
    # R's plot.lm draws Cook's distance contours at 0.5 and 1; 1 is the classic cut-off (Cook & Weisberg, 1982).
    status = "problem" if r.problem else ("watch" if worst > 0.5 else None)
    if status is None:
        return None
    top = r.details.get("top", [])
    level = cutoff if status == "problem" else 0.5
    rows = [t["row"] for t in top if t["cooks_d"] > level][:5]
    rows_text = and_list([str(x) for x in rows])
    parts = []
    if status == "problem":
        parts.append(
            M(
                "Some rows have a Cook's distance above 1, the classic sign of a row that changes the fitted "
                "line by itself: {rows}.",
                "Beberapa baris punya jarak Cook di atas 1, tanda klasik bahwa satu baris mengubah garis regresi "
                "sendirian: {rows}.",
                rows=rows_text,
            )
        )
    else:
        parts.append(
            M(
                "No row is above 1, the classic cut-off (Cook & Weisberg, 1982), but the largest Cook's "
                "distance is {d}. R's diagnostic plots also mark 0.5 as a level worth a look: {rows}.",
                "Tidak ada baris di atas 1, batas klasiknya (Cook & Weisberg, 1982), tetapi jarak Cook terbesar "
                "adalah {d}. Plot diagnostik R juga menandai 0,5 sebagai batas yang perlu dilihat: {rows}.",
                d=format_number(worst, 2),
                rows=rows_text,
            )
        )
    drop_code = f"df.drop(index={rows!r})"
    refit = ctx.formula_with()
    options = [
        _opt(
            "A",
            ("Refit without them and compare", "Estimasi ulang tanpa baris itu dan bandingkan"),
            ("the rows look genuine.", "baris itu tampak asli (bukan salah input)."),
            (
                "Readers see whether your conclusions depend on a few cases.",
                "Pembaca bisa melihat apakah kesimpulan Anda bergantung pada beberapa kasus.",
            ),
            ("Two sets of results to report.", "Ada dua set hasil yang harus dilaporkan."),
            code=(f"smf.ols({refit!r}, data={drop_code}).fit()" if refit else f"# refit on {drop_code}"),
            writeup=(
                "Results were re-estimated without the most influential observations to check whether the "
                "conclusions depend on them.",
                "Hasil diestimasi ulang tanpa observasi yang paling berpengaruh untuk memeriksa apakah kesimpulan "
                "bergantung pada observasi tersebut.",
            ),
        ),
        _opt(
            "B",
            ("Check these rows for errors", "Periksa kesalahan pada baris ini"),
            (
                "a value looks impossible, mistyped, or from a different group.",
                "ada nilai yang tampak mustahil, salah ketik, atau berasal dari kelompok lain.",
            ),
            ("Fixes the data at the source.", "Memperbaiki data dari sumbernya."),
            (
                "Takes time; and you may only remove a row you can show is wrong.",
                "Butuh waktu; dan Anda hanya boleh membuang baris yang terbukti salah.",
            ),
            code=f"df.loc[{rows!r}]",
        ),
        _opt(
            "C",
            ("Use robust regression", "Gunakan regresi robust"),
            (
                "the rows are genuine but should not steer the whole result.",
                "baris itu asli tetapi tidak semestinya mengarahkan seluruh hasil.",
            ),
            (
                "Gives less weight to unusual rows automatically, without deleting anything.",
                "Otomatis memberi bobot lebih kecil pada baris yang tidak biasa, tanpa membuang apa pun.",
            ),
            (
                "Less familiar to readers, and its standard errors work differently.",
                "Kurang dikenal pembaca, dan standard error-nya bekerja dengan cara berbeda.",
            ),
            code="sm.RLM(model.model.endog, model.model.exog).fit()",
            writeup=(
                "Because a few observations were influential, results were checked with a robust (M-estimator) regression.",
                "Karena beberapa observasi berpengaruh, hasil diperiksa dengan regresi robust (penaksir M).",
            ),
            remedy="rlm",
        ),
    ]
    sources = ["cook", "cook_weisberg", "fox", "aguinis"]
    if status == "watch":
        rec = "A"
        why = M(
            "Nothing is above the classic cut-off, so this is a light check: refit without these rows and see "
            "whether your conclusions hold (Aguinis et al., 2013).",
            "Tidak ada yang melewati batas klasik, jadi ini pemeriksaan ringan: estimasi ulang tanpa baris itu "
            "dan lihat apakah kesimpulan Anda bertahan (Aguinis et al., 2013).",
        )
    elif ctx.flagged("normality"):
        rec = "C"
        why = M(
            "The errors are also not bell-shaped, which these rows likely cause. A robust regression handles "
            "both without deleting data. Still check the rows for errors (B) first.",
            "Galat juga tidak berbentuk lonceng, yang kemungkinan disebabkan baris-baris ini. Regresi robust "
            "menangani keduanya tanpa membuang data. Tetap periksa kesalahan pada baris itu (B) dulu.",
        )
    else:
        rec = "B"
        why = M(
            "Before any fix, find out why these rows stand out: a typing error should be corrected, a genuine "
            "case should stay and be reported with and without (Aguinis et al., 2013).",
            "Sebelum memperbaiki apa pun, cari tahu mengapa baris ini menonjol: salah ketik harus dikoreksi, kasus "
            "yang asli tetap dipakai dan dilaporkan dengan dan tanpa baris itu (Aguinis et al., 2013).",
        )
    return Decision(
        issue="influence",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Look at the flagged rows in your data, then apply your choice.",
            "Lihat baris yang ditandai di data Anda, lalu terapkan pilihan Anda.",
        ),
        sources=sources,
        details={"rows": rows},
    )


# ---------------------------------------------------------------------------------------------------
# Yes/no models (logit, probit)
# ---------------------------------------------------------------------------------------------------


def _binary(results: list[Result], ctx: _Ctx) -> Decision | None:
    by = {r.key: r for r in results}
    sep = by.get("separation")
    hl = by.get("hosmer_lemeshow")
    link = by.get("link_test")
    cls = by.get("classification")
    status = _status(results)
    if status is None:
        return None
    n = ctx.n
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    parts = []
    if status == "mixed":
        parts.append(
            M(
                "{bad} {bad_verb} a problem; {ok} {ok_verb} fine.",
                "{bad} menemukan masalah; {ok} aman.",
                bad=_names(flagged),
                bad_verb="finds" if len(flagged) == 1 else "find",
                ok=_names(fine),
                ok_verb="looks" if len(fine) == 1 else "look",
            )
        )
    else:
        parts.append(
            M(
                "{bad} {verb} a problem.",
                "{bad} menandai masalah.",
                bad=_names(flagged),
                verb="flags" if len(flagged) == 1 else "flag",
            )
            if flagged
            else M(
                "The checks could not give a clear answer.",
                "Pemeriksaan tidak bisa memberi jawaban yang jelas.",
            )
        )
    parts.append(
        M(
            "These checks answer different questions. Hosmer-Lemeshow asks whether predicted chances match what "
            "happened (calibration), the link test whether the model's shape is right, and AUC how well it "
            "tells yes from no (discrimination). A model can pass one and fail another (Hosmer et al., 2013, Ch. 5).",
            "Pemeriksaan ini menjawab pertanyaan yang berbeda. Hosmer-Lemeshow menanyakan apakah peluang yang "
            "diprediksi sesuai kenyataan (kalibrasi), uji link apakah bentuk model benar, dan AUC seberapa baik "
            "model membedakan ya dari tidak (daya pembeda). Model bisa lolos satu dan gagal di yang lain "
            "(Hosmer et al., 2013, Bab 5).",
        )
    )
    curved = ctx.formula_with(add=f"I({_first_numeric_predictor(ctx) or 'x'}**2)")
    options = [
        _opt(
            "A",
            ("Keep the model as it is", "Pertahankan model apa adanya"),
            (
                "the form checks pass, or a large sample makes Hosmer-Lemeshow flag tiny misfits.",
                "pemeriksaan bentuk lolos, atau sampel besar membuat Hosmer-Lemeshow menandai ketidakcocokan kecil.",
            ),
            ("A simple model that readers can follow.", "Model sederhana yang mudah diikuti pembaca."),
            (
                "If the misfit is real, predicted chances are off for some groups.",
                "Jika ketidakcocokan itu nyata, peluang yang diprediksi meleset untuk sebagian kelompok.",
            ),
            writeup=(
                "Model fit was assessed with the Hosmer-Lemeshow test, the link test and the AUC; the model was kept as specified.",
                "Kecocokan model dinilai dengan uji Hosmer-Lemeshow, uji link dan AUC; model dipertahankan seperti "
                "spesifikasi awal.",
            ),
        ),
        _opt(
            "B",
            ("Add curved terms or interactions", "Tambahkan suku lengkung atau interaksi"),
            (
                "the link test fails, or the Hosmer-Lemeshow table shows misfit in the low or high groups.",
                "uji link gagal, atau tabel Hosmer-Lemeshow menunjukkan ketidakcocokan di kelompok rendah atau tinggi.",
            ),
            (
                "Predicted chances that match the data better.",
                "Peluang prediksi yang lebih sesuai dengan data.",
            ),
            (
                "A more complex model, and terms need a reason from theory.",
                "Model lebih rumit, dan setiap suku butuh alasan dari teori.",
            ),
            code=(f"smf.logit({curved!r}, data=df).fit()" if curved and ctx.kind == "logit" else ""),
            writeup=(
                "Because the specification checks pointed to misfit, nonlinear terms were added.",
                "Karena pemeriksaan spesifikasi menunjukkan ketidakcocokan, suku nonlinear ditambahkan.",
            ),
        ),
        _opt(
            "C",
            ("Look for stronger predictors", "Cari prediktor yang lebih kuat"),
            (
                "the model is well calibrated but tells yes from no poorly (AUC below 0.7) and prediction is your goal.",
                "model terkalibrasi baik tetapi lemah membedakan ya dari tidak (AUC di bawah 0,7) dan tujuan Anda "
                "prediksi.",
            ),
            ("Better predictions.", "Prediksi yang lebih baik."),
            ("Needs new data or new variables.", "Butuh data atau variabel baru."),
        ),
    ]
    sources = ["hosmer", "paul"]
    if sep is not None and sep.problem:
        options.append(
            _opt(
                "D",
                ("Use penalised (Firth) logistic regression", "Gunakan regresi logistik terpenalti (Firth)"),
                (
                    "some predictor perfectly separates yes from no, so ordinary estimates run off to infinity.",
                    "ada prediktor yang memisahkan ya dan tidak secara sempurna, sehingga estimasi biasa menjadi tak hingga.",
                ),
                (
                    "Finite, usable estimates and p-values, without dropping the predictor.",
                    "Estimasi dan p-value yang terhingga dan bisa dipakai, tanpa membuang prediktor.",
                ),
                (
                    "Not built into statsmodels; R's logistf package is the standard tool.",
                    "Tidak tersedia di statsmodels; paket logistf di R adalah alat standarnya.",
                ),
                code="# R: logistf::logistf(y ~ x1 + x2, data = df)",
                writeup=(
                    "Because of separation, the model was estimated by Firth's penalised maximum likelihood.",
                    "Karena terjadi separasi, model diestimasi dengan penalised maximum likelihood dari Firth.",
                ),
            )
        )
        sources += ["firth", "heinze"]
        rec = "D"
        why = M(
            "Separation makes ordinary estimates and p-values meaningless, so it must be fixed before any other "
            "check can be read. Firth's method is the standard fix (Heinze & Schemper, 2002).",
            "Separasi membuat estimasi dan p-value biasa tidak bermakna, jadi harus diperbaiki sebelum pemeriksaan "
            "lain bisa dibaca. Metode Firth adalah perbaikan standarnya (Heinze & Schemper, 2002).",
        )
    elif link is not None and link.problem:
        rec = "B"
        why = M(
            "The link test says the model's shape is off, which affects the coefficients, not only the fit. "
            "Curved terms or interactions are the usual fix (Hosmer et al., 2013, Ch. 4 and 5).",
            "Uji link menyatakan bentuk model keliru, yang memengaruhi koefisien, bukan hanya kecocokan. Suku "
            "lengkung atau interaksi adalah perbaikan yang biasa (Hosmer et al., 2013, Bab 4 dan 5).",
        )
    elif hl is not None and hl.problem:
        if n and n > 1000:
            rec = "A"
            why = M(
                "With {n} cases, Hosmer-Lemeshow flags even tiny misfits (Paul et al., 2013), and the link test "
                "finds the shape fine. Report both, and the table of observed and expected counts.",
                "Dengan {n} kasus, Hosmer-Lemeshow menandai ketidakcocokan sekecil apa pun (Paul et al., 2013), "
                "dan uji link menyatakan bentuknya aman. Laporkan keduanya, beserta tabel jumlah teramati dan "
                "harapan.",
                n=n,
            )
        else:
            rec = "B"
            why = M(
                "Predicted chances do not match what happened in some groups. Look at the Hosmer-Lemeshow table "
                "to see which, and add a curved term for the predictor that drives them (Hosmer et al., 2013, Ch. 5).",
                "Peluang yang diprediksi tidak sesuai kenyataan di beberapa kelompok. Lihat tabel Hosmer-Lemeshow "
                "untuk mengetahui kelompok mana, lalu tambahkan suku lengkung untuk prediktor yang memengaruhinya "
                "(Hosmer et al., 2013, Bab 5).",
            )
    elif cls is not None and cls.problem:
        if ctx.goal == "predict":
            rec = "C"
            why = M(
                "The model is well calibrated but separates yes from no weakly. For prediction, only better "
                "predictors can raise the AUC (Hosmer et al., 2013, Ch. 5).",
                "Model terkalibrasi baik tetapi lemah memisahkan ya dari tidak. Untuk prediksi, hanya prediktor "
                "yang lebih baik yang bisa menaikkan AUC (Hosmer et al., 2013, Bab 5).",
            )
        else:
            rec = "A"
            why = M(
                "The form and calibration checks pass. A modest AUC is common when the aim is to estimate an "
                "effect, not to predict, and is not by itself a fault (Hosmer et al., 2013, Ch. 5).",
                "Pemeriksaan bentuk dan kalibrasi lolos. AUC yang sedang umum terjadi bila tujuannya mengestimasi "
                "pengaruh, bukan memprediksi, dan itu sendiri bukan kesalahan (Hosmer et al., 2013, Bab 5).",
            )
    else:
        rec = None
        why = M(
            "The checks could not give a clear answer, so look at the observed and expected table first.",
            "Pemeriksaan tidak bisa memberi jawaban yang jelas, jadi lihat tabel teramati dan harapan terlebih dulu.",
        )
    return Decision(
        issue="binary",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Apply your choice and run pm.advise(model) again.",
            "Terapkan pilihan Anda dan jalankan pm.advise(model) lagi.",
        ),
        sources=sources,
        details={"n": n},
    )


# ---------------------------------------------------------------------------------------------------
# Count models (Poisson)
# ---------------------------------------------------------------------------------------------------


def _count(results: list[Result], ctx: _Ctx) -> Decision | None:
    by = {r.key: r for r in results}
    od = by.get("overdispersion")
    ez = by.get("excess_zeros")
    status = _status(results)
    if status is None:
        return None
    over = od is not None and od.problem and od.outcome == "over"
    under = od is not None and od.problem and od.outcome == "under"
    zeros = ez is not None and bool(ez.problem)
    parts = []
    if over and zeros:
        parts.append(
            M(
                "The counts vary more than Poisson allows, and there are more zeros than it expects.",
                "Data cacah lebih bervariasi daripada yang diizinkan Poisson, dan jumlah nolnya lebih banyak dari "
                "harapan.",
            )
        )
        parts.append(
            M(
                "These two often go together: extra spread alone produces extra zeros, so they may be one "
                "problem, not two (Cameron & Trivedi, 2013, Ch. 4).",
                "Keduanya sering muncul bersama: sebaran yang berlebih saja sudah menghasilkan nol yang berlebih, "
                "jadi mungkin itu satu masalah, bukan dua (Cameron & Trivedi, 2013, Bab 4).",
            )
        )
    elif over:
        parts.append(
            M(
                "The counts vary more than Poisson allows (overdispersion), while the number of zeros is fine.",
                "Data cacah lebih bervariasi daripada yang diizinkan Poisson (overdispersi), sedangkan jumlah nolnya "
                "wajar.",
            )
        )
    elif under:
        parts.append(
            M(
                "The counts vary less than Poisson expects (underdispersion).",
                "Data cacah kurang bervariasi dibanding harapan Poisson (underdispersi).",
            )
        )
    elif zeros:
        parts.append(
            M(
                "There are more zeros than Poisson expects, though the overall spread is fine. That points to a "
                "group that never has the event, such as people who never visit a doctor.",
                "Jumlah nol lebih banyak dari harapan Poisson, meski sebaran keseluruhannya wajar. Itu menunjukkan "
                "ada kelompok yang tidak pernah mengalami kejadiannya, seperti orang yang tidak pernah ke dokter.",
            )
        )
    else:
        parts.append(
            M(
                "The checks could not give a clear answer.",
                "Pemeriksaan tidak bisa memberi jawaban yang jelas.",
            )
        )
    parts.append(
        M(
            "Poisson coefficients stay a fair estimate either way; the problem is the standard errors and the "
            "predicted chance of each count (Wooldridge, 2020, Ch. 17).",
            "Koefisien Poisson tetap merupakan estimasi yang wajar; masalahnya ada pada standard error dan peluang "
            "prediksi tiap nilai cacah (Wooldridge, 2020, Bab 17).",
        )
    )
    f = ctx.formula
    options = [
        _opt(
            "A",
            ("Keep Poisson with robust standard errors", "Pertahankan Poisson dengan standard error robust"),
            (
                "you only need the coefficients and their p-values, not the chance of each count.",
                "Anda hanya butuh koefisien dan p-value-nya, bukan peluang tiap nilai cacah.",
            ),
            (
                "Valid p-values with the same, easy coefficients, whatever the spread.",
                "p-value yang sahih dengan koefisien yang sama dan mudah dibaca, apa pun sebarannya.",
            ),
            (
                "Predicted chances of each count (such as zero) stay wrong.",
                "Peluang prediksi tiap nilai cacah (misalnya nol) tetap keliru.",
            ),
            code=ctx.code('cov_type="HC0"'),
            writeup=(
                "The Poisson model was estimated with robust standard errors, which remain valid when the variance differs from the mean.",
                "Model Poisson diestimasi dengan standard error robust, yang tetap sahih bila varians berbeda dari rata-rata.",
            ),
        ),
        _opt(
            "B",
            ("Switch to negative binomial", "Beralih ke binomial negatif"),
            (
                "the counts vary more than the mean, which is very common.",
                "data cacah lebih bervariasi dari rata-ratanya, yang sangat umum.",
            ),
            (
                "Right standard errors and better predicted chances, including more zeros.",
                "Standard error yang benar dan peluang prediksi yang lebih baik, termasuk lebih banyak nol.",
            ),
            (
                "One extra parameter, and it cannot handle counts that vary less than the mean.",
                "Satu parameter tambahan, dan tidak bisa menangani data cacah yang kurang bervariasi dari rata-ratanya.",
            ),
            code=(
                f"smf.negativebinomial({f!r}, data=df).fit()"
                if f
                else "sm.NegativeBinomial(model.model.endog, model.model.exog).fit()"
            ),
            writeup=(
                "Because the counts were overdispersed, a negative binomial model was used.",
                "Karena data cacah mengalami overdispersi, digunakan model binomial negatif.",
            ),
        ),
        _opt(
            "C",
            ("Use a zero-inflated or hurdle model", "Gunakan model zero-inflated atau hurdle"),
            (
                "some cases can never have the event, so the zeros come from two sources.",
                "sebagian kasus tidak mungkin mengalami kejadiannya, sehingga nol berasal dari dua sumber.",
            ),
            (
                "Separates 'never' from 'not this time', which can be a finding in itself.",
                "Memisahkan 'tidak pernah' dari 'kali ini tidak', yang bisa menjadi temuan tersendiri.",
            ),
            (
                "Two sets of coefficients to explain, and you need a reason why some cases are always zero.",
                "Ada dua set koefisien yang harus dijelaskan, dan Anda butuh alasan mengapa sebagian kasus selalu nol.",
            ),
            code="sm.ZeroInflatedPoisson(model.model.endog, model.model.exog, exog_infl=model.model.exog).fit()",
            writeup=(
                "Because there were more zeros than a Poisson model predicts, a zero-inflated model was used.",
                "Karena jumlah nol melebihi prediksi model Poisson, digunakan model zero-inflated.",
            ),
        ),
    ]
    if over:
        rec = "B"
        why = (
            M(
                "Negative binomial handles the extra spread, and that often accounts for the extra zeros too. Fit it "
                "first; move to a zero-inflated model only if there are still too many zeros (Cameron & Trivedi, "
                "2013, Ch. 4).",
                "Binomial negatif menangani sebaran yang berlebih, dan itu sering juga menjelaskan nol yang berlebih. "
                "Coba itu dulu; pindah ke model zero-inflated hanya jika jumlah nol masih terlalu banyak (Cameron & "
                "Trivedi, 2013, Bab 4).",
            )
            if zeros
            else M(
                "Negative binomial is built for counts that vary more than their mean, and it gives right standard "
                "errors and predicted chances (Cameron & Trivedi, 2013, Ch. 3). Poisson with robust standard errors "
                "(A) is a fine choice if you only need the coefficients.",
                "Binomial negatif dibuat untuk data cacah yang lebih bervariasi dari rata-ratanya, dan memberi "
                "standard error serta peluang prediksi yang benar (Cameron & Trivedi, 2013, Bab 3). Poisson dengan "
                "standard error robust (A) juga baik jika Anda hanya butuh koefisien.",
            )
        )
    elif under:
        rec = "A"
        why = M(
            "Negative binomial cannot model counts that vary less than their mean. Robust standard errors keep the "
            "Poisson coefficients and fix the p-values (Wooldridge, 2020, Ch. 17).",
            "Binomial negatif tidak bisa memodelkan data cacah yang kurang bervariasi dari rata-ratanya. Standard "
            "error robust mempertahankan koefisien Poisson dan memperbaiki p-value (Wooldridge, 2020, Bab 17).",
        )
    elif zeros:
        rec = "C"
        why = M(
            "The spread is fine but the zeros are not, which points to a separate group that is always zero "
            "(Cameron & Trivedi, 2013, Ch. 4).",
            "Sebarannya wajar tetapi jumlah nolnya tidak, yang menunjukkan ada kelompok terpisah yang selalu nol "
            "(Cameron & Trivedi, 2013, Bab 4).",
        )
    else:
        rec = None
        why = M(
            "The checks could not give a clear answer.", "Pemeriksaan tidak bisa memberi jawaban yang jelas."
        )
    return Decision(
        issue="count",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Fit your choice and compare it with the Poisson model, for example by AIC (lower is better).",
            "Estimasi pilihan Anda dan bandingkan dengan model Poisson, misalnya dengan AIC (lebih kecil lebih baik).",
        ),
        sources=["cameron_trivedi", "wooldridge"],
        details={"over": over, "under": under, "zeros": zeros},
    )


# ---------------------------------------------------------------------------------------------------
# Panel models
# ---------------------------------------------------------------------------------------------------


def _panel(results: list[Result], ctx: _Ctx) -> Decision | None:
    by = {r.key: r for r in results}
    hm = by.get("hausman")
    pool = by.get("poolability")
    if hm is None and pool is None:
        return None
    unreliable = bool(hm is not None and hm.details.get("warnings"))
    hm_fe = hm is not None and hm.problem is True
    effects = pool is not None and pool.problem is True
    conflict = hm is not None and pool is not None and hm_fe and not effects
    status = "mixed" if conflict or unreliable else "choice"
    parts = []
    if pool is not None:
        parts.append(
            M(
                "The F test {says} that units differ in ways the predictors do not capture.",
                "Uji F {says_id} bahwa unit-unit berbeda dengan cara yang tidak ditangkap prediktor.",
                says="finds" if effects else "does not find",
                says_id="menemukan" if effects else "tidak menemukan",
            )
        )
    if hm is not None:
        parts.append(
            M(
                "The Hausman test {says}.",
                "Uji Hausman {says_id}.",
                says=(
                    "finds that those unit differences are linked to the predictors, so random effects would be biased"
                    if hm_fe
                    else "finds no link between the unit differences and the predictors"
                ),
                says_id=(
                    "menemukan bahwa perbedaan unit itu terkait dengan prediktor, sehingga random effects akan bias"
                    if hm_fe
                    else "tidak menemukan keterkaitan antara perbedaan unit dan prediktor"
                ),
            )
        )
    if unreliable:
        parts.append(
            M(
                "But the Hausman statistic came out in a way that makes it unreliable here.",
                "Namun statistik Hausman keluar dengan cara yang membuatnya tidak bisa diandalkan di sini.",
            )
        )
    if conflict:
        parts.append(
            M(
                "The two tests point different ways, which happens when the unit effects are small but linked to "
                "the predictors.",
                "Kedua uji mengarah ke arah berbeda, yang terjadi bila pengaruh unit kecil tetapi terkait dengan prediktor.",
            )
        )
    options = [
        _opt(
            "A",
            ("Pooled OLS", "Pooled OLS"),
            (
                "units do not differ beyond what the predictors capture.",
                "unit-unit tidak berbeda di luar yang ditangkap prediktor.",
            ),
            (
                "The simplest model, and it keeps variables that never change over time.",
                "Model paling sederhana, dan tetap memuat variabel yang tidak berubah antarwaktu.",
            ),
            (
                "Biased if units have their own hidden traits linked to the predictors.",
                "Bias jika unit punya ciri tersembunyi yang terkait dengan prediktor.",
            ),
            code="PooledOLS.from_formula('y ~ 1 + x', df).fit(cov_type='clustered', cluster_entity=True)",
            writeup=(
                "Because the tests found no unit-specific effects, pooled OLS with standard errors clustered by unit was used.",
                "Karena uji tidak menemukan pengaruh khusus unit, digunakan pooled OLS dengan standard error yang "
                "dikelompokkan per unit.",
            ),
        ),
        _opt(
            "B",
            ("Fixed effects", "Fixed effects"),
            (
                "each unit has hidden traits that may be linked to the predictors.",
                "setiap unit punya ciri tersembunyi yang mungkin terkait dengan prediktor.",
            ),
            (
                "Removes every unit trait that does not change over time, measured or not.",
                "Menghapus setiap ciri unit yang tidak berubah antarwaktu, terukur maupun tidak.",
            ),
            (
                "Less precise, and you cannot estimate the effect of anything that never changes within a unit.",
                "Kurang presisi, dan Anda tidak bisa mengestimasi pengaruh hal yang tidak pernah berubah dalam satu unit.",
            ),
            code="PanelOLS.from_formula('y ~ 1 + x + EntityEffects', df).fit(cov_type='clustered', cluster_entity=True)",
            writeup=(
                "Following the Hausman test, a fixed effects model with standard errors clustered by unit was used.",
                "Berdasarkan uji Hausman, digunakan model fixed effects dengan standard error yang dikelompokkan per unit.",
            ),
        ),
        _opt(
            "C",
            ("Random effects", "Random effects"),
            (
                "units differ, but their hidden traits are not linked to the predictors.",
                "unit-unit berbeda, tetapi ciri tersembunyinya tidak terkait dengan prediktor.",
            ),
            (
                "More precise than fixed effects, and keeps variables that never change.",
                "Lebih presisi daripada fixed effects, dan tetap memuat variabel yang tidak berubah.",
            ),
            (
                "Biased if the hidden traits are linked to the predictors.",
                "Bias jika ciri tersembunyi terkait dengan prediktor.",
            ),
            code="RandomEffects.from_formula('y ~ 1 + x', df).fit(cov_type='clustered', cluster_entity=True)",
            writeup=(
                "Following the Hausman test, a random effects model was used.",
                "Berdasarkan uji Hausman, digunakan model random effects.",
            ),
        ),
        _opt(
            "D",
            ("Correlated random effects (Mundlak)", "Correlated random effects (Mundlak)"),
            (
                "the Hausman test is unreliable, or you want a robust version of the same choice.",
                "uji Hausman tidak bisa diandalkan, atau Anda ingin versi robust dari pilihan yang sama.",
            ),
            (
                "Gives the fixed effects answer and a robust test of fixed against random effects in one model.",
                "Memberi jawaban fixed effects dan uji robust fixed lawan random effects dalam satu model.",
            ),
            (
                "Needs an extra column per predictor (its unit average).",
                "Butuh satu kolom tambahan untuk setiap prediktor (rata-rata per unit).",
            ),
            code="df['x_mean'] = df.groupby(level=0)['x'].transform('mean')  # then random effects with x and x_mean",
            writeup=(
                "Because the classic Hausman test was unreliable, a correlated random effects (Mundlak) model was used.",
                "Karena uji Hausman klasik tidak bisa diandalkan, digunakan model correlated random effects (Mundlak).",
            ),
        ),
    ]
    if unreliable:
        rec = "D"
        why = M(
            "When the classic Hausman test breaks down, the Mundlak version gives the same answer in a form that "
            "stays valid, also with clustered standard errors (Wooldridge, 2010, Ch. 10).",
            "Bila uji Hausman klasik gagal, versi Mundlak memberi jawaban yang sama dalam bentuk yang tetap sahih, "
            "juga dengan standard error berkelompok (Wooldridge, 2010, Bab 10).",
        )
    elif hm_fe:
        rec = "B"
        why = (
            M(
                "Fixed effects is right whether or not the unit traits are linked to the predictors; it only costs "
                "precision. When tests disagree, it is the safe choice (Wooldridge, 2020, Ch. 14).",
                "Fixed effects tetap benar baik ciri unit terkait dengan prediktor maupun tidak; biayanya hanya "
                "presisi. Bila uji tidak sepakat, inilah pilihan yang aman (Wooldridge, 2020, Bab 14).",
            )
            if conflict
            else M(
                "The unit traits are linked to the predictors, so random effects would be biased and fixed effects "
                "is needed (Wooldridge, 2020, Ch. 14).",
                "Ciri unit terkait dengan prediktor, sehingga random effects akan bias dan fixed effects diperlukan "
                "(Wooldridge, 2020, Bab 14).",
            )
        )
    elif hm is not None and effects:
        rec = "C"
        why = M(
            "Units do differ, but not in a way linked to the predictors, so random effects is unbiased and more "
            "precise than fixed effects (Wooldridge, 2020, Ch. 14).",
            "Unit-unit memang berbeda, tetapi tidak terkait dengan prediktor, sehingga random effects tidak bias dan "
            "lebih presisi daripada fixed effects (Wooldridge, 2020, Bab 14).",
        )
    elif hm is not None:
        rec = "C" if pool is None else "A"
        why = (
            M(
                "No sign that unit traits are linked to the predictors, so random effects is fine. Show fixed effects "
                "alongside as a check.",
                "Tidak ada tanda ciri unit terkait dengan prediktor, jadi random effects aman. Tampilkan fixed effects "
                "di sampingnya sebagai pembanding.",
            )
            if pool is None
            else M(
                "Neither test finds unit effects that matter, so the simplest model is enough. Cluster the standard "
                "errors by unit, since rows from the same unit are rarely independent (Cameron & Miller, 2015).",
                "Kedua uji tidak menemukan pengaruh unit yang berarti, jadi model paling sederhana sudah cukup. "
                "Kelompokkan standard error per unit, karena baris dari unit yang sama jarang saling bebas (Cameron & "
                "Miller, 2015).",
            )
        )
    elif effects:
        rec = "B"
        why = M(
            "Units differ in ways the predictors miss. Fixed effects is right whether or not those differences are "
            "linked to the predictors. To see if random effects would also do, fit it and run pm.hausman(fe, re).",
            "Unit-unit berbeda dengan cara yang tidak ditangkap prediktor. Fixed effects tetap benar baik perbedaan "
            "itu terkait dengan prediktor maupun tidak. Untuk melihat apakah random effects juga cukup, estimasi "
            "lalu jalankan pm.hausman(fe, re).",
        )
    else:
        rec = "A"
        why = M(
            "The F test finds no unit differences beyond the predictors, so pooled OLS is enough. Cluster the "
            "standard errors by unit (Cameron & Miller, 2015).",
            "Uji F tidak menemukan perbedaan unit di luar prediktor, jadi pooled OLS sudah cukup. Kelompokkan "
            "standard error per unit (Cameron & Miller, 2015).",
        )
    links = [
        M(
            "Whatever you choose, cluster the standard errors by unit: rows from the same unit are rarely "
            "independent (Cameron & Miller, 2015).",
            "Apa pun pilihan Anda, kelompokkan standard error per unit: baris dari unit yang sama jarang saling "
            "bebas (Cameron & Miller, 2015).",
        )
    ]
    return Decision(
        issue="panel",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Report the model you chose, and show the other as a robustness check.",
            "Laporkan model yang Anda pilih, dan tampilkan yang lain sebagai uji ketahanan.",
        ),
        sources=["wooldridge", "wooldridge2010", "cameron_miller"],
        links=links,
        details={"hausman_says_fe": hm_fe, "unit_effects": effects, "hausman_unreliable": unreliable},
    )


# ---------------------------------------------------------------------------------------------------
# Instrumental variables
# ---------------------------------------------------------------------------------------------------


def _iv(results: list[Result], ctx: _Ctx) -> Decision | None:
    weak_r = next((r for r in results if r.test.startswith("First-stage F test")), None)
    over_r = next((r for r in results if r.test.startswith("Sargan test")), None)
    endo_r = next((r for r in results if r.test.startswith("Wu-Hausman test")), None)
    weak = bool(weak_r is not None and weak_r.problem)
    invalid = bool(over_r is not None and over_r.problem)
    endog = bool(
        endo_r is not None
        and endo_r.p_value is not None
        and endo_r.alpha is not None
        and endo_r.p_value < endo_r.alpha
    )
    status = "problem" if (weak or invalid) else "choice"
    parts = []
    if weak_r is not None:
        parts.append(
            M(
                "The instruments are {w} (lowest first-stage F = {f}; the rule of thumb is 10, Staiger & Stock, 1997).",
                "Instrumennya {w_id} (F tahap pertama terendah = {f}; aturan praktisnya 10, Staiger & Stock, 1997).",
                w="weak" if weak else "strong enough",
                w_id="lemah" if weak else "cukup kuat",
                f=format_number(weak_r.statistic, 1),
            )
        )
    if over_r is not None:
        parts.append(
            M(
                "The Sargan test {s}.",
                "Uji Sargan {s_id}.",
                s="suggests at least one instrument is not valid"
                if invalid
                else "finds no sign of an invalid instrument",
                s_id=(
                    "menunjukkan setidaknya satu instrumen tidak valid"
                    if invalid
                    else "tidak menemukan tanda instrumen yang tidak valid"
                ),
            )
        )
    if endo_r is not None:
        parts.append(
            M(
                "The Wu-Hausman test {s}.",
                "Uji Wu-Hausman {s_id}.",
                s="finds the variable endogenous, so OLS would be biased"
                if endog
                else "finds no clear sign that the variable is endogenous",
                s_id=(
                    "menemukan variabelnya endogen, sehingga OLS akan bias"
                    if endog
                    else "tidak menemukan tanda jelas bahwa variabelnya endogen"
                ),
            )
        )
    if weak and endo_r is not None:
        parts.append(
            M(
                "With weak instruments, the Wu-Hausman test has little power, so 'no sign' is weak evidence.",
                "Dengan instrumen lemah, uji Wu-Hausman kurang bertenaga, jadi 'tidak ada tanda' adalah bukti yang lemah.",
            )
        )
    options = [
        _opt(
            "A",
            ("Keep the IV (2SLS) estimate", "Pertahankan estimasi IV (2SLS)"),
            (
                "the instruments are strong and valid, and the variable is endogenous.",
                "instrumen kuat dan valid, dan variabelnya endogen.",
            ),
            ("Corrects the bias that OLS would have.", "Mengoreksi bias yang akan dimiliki OLS."),
            ("Less precise than OLS.", "Kurang presisi dibanding OLS."),
            writeup=(
                "The model was estimated by two-stage least squares; the instruments were strong and passed the overidentification test.",
                "Model diestimasi dengan two-stage least squares; instrumen kuat dan lolos uji overidentifikasi.",
            ),
        ),
        _opt(
            "B",
            ("Use LIML and weak-instrument-robust tests", "Gunakan LIML dan uji yang tahan instrumen lemah"),
            ("the instruments are weak.", "instrumennya lemah."),
            (
                "Estimates and tests that stay reliable when instruments are weak.",
                "Estimasi dan uji yang tetap andal saat instrumen lemah.",
            ),
            (
                "Wider confidence intervals, which is the honest price of weak instruments.",
                "Selang kepercayaan lebih lebar, yang merupakan harga jujur dari instrumen lemah.",
            ),
            code="IVLIML.from_formula('y ~ 1 + exog + [endog ~ instruments]', df).fit()",
            writeup=(
                "Because the instruments were weak, the model was estimated by LIML.",
                "Karena instrumennya lemah, model diestimasi dengan LIML.",
            ),
        ),
        _opt(
            "C",
            ("Use OLS", "Gunakan OLS"),
            (
                "the instruments are strong and the variable is not endogenous.",
                "instrumennya kuat dan variabelnya tidak endogen.",
            ),
            ("More precise estimates than IV.", "Estimasi yang lebih presisi daripada IV."),
            ("Biased if the variable really is endogenous.", "Bias jika variabelnya memang endogen."),
            writeup=(
                "Because the endogeneity test found no evidence of endogeneity, OLS was reported, with IV as a robustness check.",
                "Karena uji endogenitas tidak menemukan bukti endogenitas, OLS dilaporkan, dengan IV sebagai uji ketahanan.",
            ),
        ),
        _opt(
            "D",
            ("Rethink the instruments", "Tinjau ulang instrumennya"),
            (
                "the Sargan test rejects, so at least one instrument may affect y directly.",
                "uji Sargan menolak, jadi setidaknya satu instrumen mungkin memengaruhi y secara langsung.",
            ),
            (
                "A valid estimate, once the bad instrument is found.",
                "Estimasi yang valid, setelah instrumen yang buruk ditemukan.",
            ),
            (
                "The test cannot say which instrument is the bad one; that takes theory.",
                "Uji ini tidak bisa menunjukkan instrumen mana yang buruk; itu butuh teori.",
            ),
        ),
    ]
    if invalid:
        rec = "D"
        why = M(
            "An invalid instrument makes the IV estimate biased, however strong it is, so fix that first "
            "(Wooldridge, 2020, Ch. 15).",
            "Instrumen yang tidak valid membuat estimasi IV bias, sekuat apa pun instrumennya, jadi perbaiki itu "
            "dulu (Wooldridge, 2020, Bab 15).",
        )
    elif weak:
        rec = "B"
        why = M(
            "Weak instruments push 2SLS toward the OLS answer and make its p-values wrong; LIML and robust tests "
            "hold up much better (Staiger & Stock, 1997; Stock & Yogo, 2005). Report OLS alongside.",
            "Instrumen lemah mendorong 2SLS mendekati jawaban OLS dan membuat p-value-nya keliru; LIML dan uji "
            "robust jauh lebih tahan (Staiger & Stock, 1997; Stock & Yogo, 2005). Laporkan OLS di sampingnya.",
        )
    elif endog:
        rec = "A"
        why = M(
            "The instruments are strong and the variable is endogenous, which is exactly the case IV is for "
            "(Wooldridge, 2020, Ch. 15).",
            "Instrumennya kuat dan variabelnya endogen, persis kasus yang menjadi tujuan IV (Wooldridge, 2020, Bab 15).",
        )
    else:
        rec = "C"
        why = M(
            "With strong instruments and no sign of endogeneity, OLS and IV agree and OLS is more precise "
            "(Wooldridge, 2020, Ch. 15). Report IV as a robustness check.",
            "Dengan instrumen kuat dan tanpa tanda endogenitas, OLS dan IV sepakat dan OLS lebih presisi "
            "(Wooldridge, 2020, Bab 15). Laporkan IV sebagai uji ketahanan.",
        )
    return Decision(
        issue="iv",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Report your chosen estimate together with the first-stage F.",
            "Laporkan estimasi pilihan Anda bersama F tahap pertama.",
        ),
        sources=["wooldridge", "staiger_stock", "stock_yogo"],
        details={"weak": weak, "invalid": invalid, "endogenous": endog},
    )


# ---------------------------------------------------------------------------------------------------
# Stationarity (ADF and KPSS)
# ---------------------------------------------------------------------------------------------------


def _stationarity_pairs(results: list[Result]) -> list[tuple[str, Result | None, Result | None]]:
    """Pair ADF and KPSS results in order, by the series name when the advisor ran them."""
    adfs = [r for r in results if r.key == "adf"]
    kpsss = [r for r in results if r.key == "kpss"]
    pairs = []
    for i in range(max(len(adfs), len(kpsss))):
        a = adfs[i] if i < len(adfs) else None
        k = kpsss[i] if i < len(kpsss) else None
        name = str((a or k).details.get("series", f"series {i + 1}"))  # type: ignore[union-attr]
        pairs.append((name, a, k))
    return pairs


def _stationarity(results: list[Result], ctx: _Ctx) -> list[Decision]:
    out = []
    for name, a, k in _stationarity_pairs(results):
        adf_steady = a is not None and a.problem is False
        kpss_steady = k is not None and k.problem is False
        evidence = [r for r in (a, k) if r is not None]
        trend = (a or k).details.get("trend", "c")  # type: ignore[union-attr]
        if a is not None and k is not None:
            if adf_steady and kpss_steady:
                continue
            status = "problem" if (not adf_steady and not kpss_steady) else "mixed"
        else:
            only = a or k
            if only is not None and only.problem is False:
                continue
            status = "problem"
        parts = [
            M(
                "ADF starts from 'the series wanders' and KPSS from 'the series is steady'. Reading both avoids "
                "trusting one test that had too little data to decide (Kwiatkowski et al., 1992).",
                "ADF berangkat dari anggapan 'deret mengembara' dan KPSS dari 'deret stabil'. Membaca keduanya "
                "mencegah kita memercayai satu uji yang datanya terlalu sedikit untuk memutuskan (Kwiatkowski et "
                "al., 1992).",
            )
        ]
        if a is not None and k is not None:
            if not adf_steady and not kpss_steady:
                parts.append(M("Both say {s} wanders.", "Keduanya menyatakan {s} mengembara.", s=name))
            elif adf_steady:
                parts.append(
                    M(
                        "ADF says {s} is steady, KPSS says it wanders. This often happens with a trend or a sudden "
                        "break in the series (Perron, 1989).",
                        "ADF menyatakan {s} stabil, KPSS menyatakan mengembara. Ini sering terjadi bila ada tren atau "
                        "patahan mendadak pada deret (Perron, 1989).",
                        s=name,
                    )
                )
            else:
                parts.append(
                    M(
                        "Neither test finds clear evidence for {s}: ADF cannot rule out wandering and KPSS cannot "
                        "rule out steadiness. The series may be too short to tell.",
                        "Kedua uji tidak menemukan bukti jelas untuk {s}: ADF tidak bisa menyingkirkan kemungkinan "
                        "mengembara dan KPSS tidak bisa menyingkirkan kemungkinan stabil. Deretnya mungkin terlalu "
                        "pendek untuk disimpulkan.",
                        s=name,
                    )
                )
        else:
            parts.append(
                M(
                    "Only one of the two tests ran, and it says {s} wanders. Run pm.stationarity(series) to read both.",
                    "Hanya satu dari dua uji yang dijalankan, dan uji itu menyatakan {s} mengembara. Jalankan "
                    "pm.stationarity(series) untuk membaca keduanya.",
                    s=name,
                )
            )
        options = [
            _opt(
                "A",
                ("Use the changes (difference the series)", "Gunakan perubahannya (differencing)"),
                (
                    "the series wanders, or the tests cannot tell and you want the safe choice.",
                    "deret mengembara, atau uji tidak bisa memutuskan dan Anda ingin pilihan yang aman.",
                ),
                (
                    "Protects against spurious regression, where two wandering series look related when they are not.",
                    "Melindungi dari regresi lancung, saat dua deret yang mengembara tampak berhubungan padahal tidak.",
                ),
                (
                    "Long-run information in the levels is lost, and the model is about changes.",
                    "Informasi jangka panjang dalam level hilang, dan model menjadi tentang perubahan.",
                ),
                code="series.diff().dropna()",
                writeup=(
                    "Because the series was not stationary, it was used in first differences.",
                    "Karena deret tidak stasioner, deret digunakan dalam bentuk diferensi pertama.",
                ),
            ),
            _opt(
                "B",
                ("Test again with a trend", "Uji lagi dengan tren"),
                (
                    "the plot shows a steady upward or downward drift.",
                    "plot menunjukkan pergerakan naik atau turun yang konsisten.",
                ),
                (
                    "A series that is steady around a trend can be used in levels with a time trend.",
                    "Deret yang stabil di sekitar tren bisa digunakan dalam level dengan tren waktu.",
                ),
                ("One more test to run and report.", "Satu uji lagi yang harus dijalankan dan dilaporkan."),
                code="pm.stationarity(series, trend='ct')",
            ),
            _opt(
                "C",
                ("Test for a long-run link (cointegration)", "Uji hubungan jangka panjang (kointegrasi)"),
                (
                    "you want to relate this series to other wandering series in levels.",
                    "Anda ingin menghubungkan deret ini dengan deret lain yang juga mengembara dalam level.",
                ),
                (
                    "If they share a long-run link, you can keep the levels in an error-correction model.",
                    "Jika ada hubungan jangka panjang, Anda bisa mempertahankan level dalam model koreksi kesalahan.",
                ),
                ("Needs the other series and another test.", "Butuh deret lain dan uji tambahan."),
                code="pm.johansen(df)  # or pm.engle_granger(y, x)",
            ),
            _opt(
                "D",
                ("Use the series in levels", "Gunakan deret dalam level"),
                ("both tests agree the series is steady.", "kedua uji sepakat deret stabil."),
                ("Keeps all the information.", "Mempertahankan semua informasi."),
                (
                    "If it really wanders, a regression can show links that are not there (Granger & Newbold, 1974).",
                    "Jika memang mengembara, regresi bisa menunjukkan hubungan yang sebenarnya tidak ada (Granger & "
                    "Newbold, 1974).",
                ),
            ),
        ]
        sources = ["kpss", "granger_newbold", "enders", "wooldridge"]
        if status == "problem":
            rec = "A"
            why = M(
                "The series wanders. In a regression with other wandering series, use its changes, unless a "
                "cointegration test (C) finds a long-run link (Wooldridge, 2020, Ch. 18; Enders, 2015, Ch. 4).",
                "Deret mengembara. Dalam regresi dengan deret lain yang juga mengembara, gunakan perubahannya, kecuali "
                "uji kointegrasi (C) menemukan hubungan jangka panjang (Wooldridge, 2020, Bab 18; Enders, 2015, Bab 4).",
            )
        elif adf_steady and trend == "c":
            rec = "B"
            sources.append("perron")
            why = M(
                "This pattern is typical of a series that drifts around a trend. Testing with a trend settles it; "
                "if a plot shows a sudden jump, a break may be the cause (Perron, 1989).",
                "Pola ini khas untuk deret yang bergerak di sekitar tren. Menguji dengan tren akan memastikannya; "
                "jika plot menunjukkan lonjakan mendadak, patahan mungkin penyebabnya (Perron, 1989).",
            )
        else:
            rec = "A"
            why = M(
                "When the tests cannot agree, differencing is the safer mistake: it costs some long-run information, "
                "while treating a wandering series as steady can produce links that are not there (Granger & "
                "Newbold, 1974).",
                "Bila uji tidak sepakat, differencing adalah kesalahan yang lebih aman: kerugiannya sebagian informasi "
                "jangka panjang, sedangkan menganggap deret mengembara sebagai stabil bisa menghasilkan hubungan yang "
                "tidak ada (Granger & Newbold, 1974).",
            )
        title = M("Does {s} wander? (stationarity)", "Apakah {s} mengembara? (stasioneritas)", s=name)
        out.append(
            Decision(
                issue="stationarity",
                status=status,
                results=evidence,
                options=options,
                recommended=rec,
                situation_msg=join(parts),
                why_msg=why,
                next_msg=M(
                    "Plot the series, apply your choice, and test the result again.",
                    "Buat plot deret, terapkan pilihan Anda, lalu uji hasilnya lagi.",
                ),
                sources=sources,
                details={"series": name, "trend": trend},
                title_msg=title,
            )
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Cointegration
# ---------------------------------------------------------------------------------------------------


def _cointegration(results: list[Result], ctx: _Ctx) -> Decision | None:
    eg = next((r for r in results if r.key == "engle_granger"), None)
    jo = next((r for r in results if r.test.startswith("Johansen test")), None)
    eg_tied = eg is not None and eg.problem is False
    jo_tied = jo is not None and jo.problem is False
    n_series = len(jo.details.get("columns", [])) if jo is not None else 2
    if eg is not None and jo is not None:
        status = "unclear" if jo.problem is None else "mixed" if eg_tied != jo_tied else "choice"
    else:
        only = eg or jo
        status = "unclear" if only is None or only.problem is None else "choice"
    tied: bool | None
    if jo is not None and jo.problem is not None:
        tied = jo_tied
    elif eg is not None:
        tied = eg_tied
    else:
        tied = None
    parts = []
    if eg is not None:
        parts.append(
            M(
                "Engle-Granger {s} a long-run link.",
                "Engle-Granger {s_id} hubungan jangka panjang.",
                s="finds" if eg_tied else "does not find",
                s_id="menemukan" if eg_tied else "tidak menemukan",
            )
        )
    if jo is not None:
        rank = jo.details.get("rank")
        parts.append(
            M(
                "Johansen finds {r} long-run link(s) among {k} series.",
                "Johansen menemukan {r} hubungan jangka panjang di antara {k} deret.",
                r=rank if rank is not None else "?",
                k=n_series,
            )
        )
    if status == "mixed":
        parts.append(
            M(
                "Engle-Granger tests one equation and depends on which series is on the left; Johansen tests all the "
                "series together and is usually more powerful (Enders, 2015, Ch. 6).",
                "Engle-Granger menguji satu persamaan dan bergantung pada deret mana yang di sebelah kiri; Johansen "
                "menguji semua deret bersama dan biasanya lebih bertenaga (Enders, 2015, Bab 6).",
            )
        )
    options = [
        _opt(
            "A",
            ("Error-correction model (keep the levels)", "Model koreksi kesalahan (pertahankan level)"),
            ("the series share a long-run link.", "deret-deret memiliki hubungan jangka panjang."),
            (
                "Gives both the long-run link and how fast the series return to it after a shock.",
                "Memberi hubungan jangka panjang sekaligus seberapa cepat deret kembali setelah guncangan.",
            ),
            ("A more complex model to explain.", "Model yang lebih rumit untuk dijelaskan."),
            writeup=(
                "Because the series were cointegrated, an error-correction model was estimated.",
                "Karena deret-deret terkointegrasi, diestimasi model koreksi kesalahan.",
            ),
        ),
        _opt(
            "B",
            ("Model the changes (differences)", "Modelkan perubahannya (diferensi)"),
            (
                "the series wander but share no long-run link.",
                "deret mengembara tetapi tidak memiliki hubungan jangka panjang.",
            ),
            ("Avoids spurious regression.", "Menghindari regresi lancung."),
            ("Says nothing about the long run.", "Tidak mengatakan apa pun tentang jangka panjang."),
            code="df.diff().dropna()",
            writeup=(
                "Because no cointegration was found, the model was estimated in first differences.",
                "Karena tidak ditemukan kointegrasi, model diestimasi dalam diferensi pertama.",
            ),
        ),
        _opt(
            "C",
            (
                "Re-run with other lag or trend settings",
                "Jalankan ulang dengan pengaturan lag atau tren lain",
            ),
            (
                "the answer changes with small changes in settings.",
                "jawaban berubah dengan sedikit perubahan pengaturan.",
            ),
            ("Shows whether the finding is robust.", "Menunjukkan apakah temuan itu kokoh."),
            (
                "Risk of searching until a test agrees with you.",
                "Risiko mencari-cari sampai ada uji yang setuju dengan Anda.",
            ),
            code="pm.johansen(df, det_order=1, k_ar_diff=2)",
        ),
    ]
    if tied is None:
        rec = "C"
        why = M(
            "The test could not give a clear answer, so check how the result depends on the settings.",
            "Uji tidak bisa memberi jawaban yang jelas, jadi periksa bagaimana hasilnya bergantung pada pengaturan.",
        )
    elif status == "mixed":
        rec = "A" if tied else "B"
        why = M(
            "Follow Johansen: it uses all {k} series at once and does not depend on which one you put on the left "
            "(Enders, 2015, Ch. 6). Re-running with other settings (C) is a good check.",
            "Ikuti Johansen: uji ini memakai ke-{k} deret sekaligus dan tidak bergantung pada deret mana yang di "
            "sebelah kiri (Enders, 2015, Bab 6). Menjalankan ulang dengan pengaturan lain (C) adalah pemeriksaan yang baik.",
            k=n_series,
        )
    elif tied:
        rec = "A"
        why = M(
            "The series share a long-run link, so an error-correction model keeps that information (Engle & Granger, 1987).",
            "Deret-deret memiliki hubungan jangka panjang, jadi model koreksi kesalahan mempertahankan informasi itu "
            "(Engle & Granger, 1987).",
        )
    else:
        rec = "B"
        why = M(
            "Without a long-run link, a regression in levels could show links that are not there, so model the changes "
            "(Granger & Newbold, 1974).",
            "Tanpa hubungan jangka panjang, regresi dalam level bisa menunjukkan hubungan yang tidak ada, jadi modelkan "
            "perubahannya (Granger & Newbold, 1974).",
        )
    return Decision(
        issue="cointegration",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Fit your chosen model, for example with statsmodels' VECM or a regression in differences.",
            "Estimasi model pilihan Anda, misalnya dengan VECM dari statsmodels atau regresi dalam diferensi.",
        ),
        sources=["engle_granger", "enders", "granger_newbold"],
        details={"tied": tied},
    )


# ---------------------------------------------------------------------------------------------------
# Bayesian models
# ---------------------------------------------------------------------------------------------------


def _bayes_sampling(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = {r.key: r for r in results if r.problem is True}
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    parts = []
    if status == "mixed":
        parts.append(
            M(
                "{bad} {verb} a problem, while {ok} look fine.",
                "{bad} menunjukkan masalah, sedangkan {ok} tampak aman.",
                bad=_names(flagged),
                verb="shows" if len(flagged) == 1 else "show",
                ok=_names(fine),
            )
        )
        parts.append(
            M(
                "One failed check is enough not to trust the draws: each looks for a different way the sampler can "
                "go wrong (Vehtari et al., 2021; Betancourt, 2017).",
                "Satu pemeriksaan yang gagal sudah cukup untuk tidak memercayai hasil sampling: setiap pemeriksaan "
                "mencari cara berbeda sampler bisa gagal (Vehtari et al., 2021; Betancourt, 2017).",
            )
        )
    else:
        parts.append(
            M(
                "{bad} {verb} a problem.",
                "{bad} menunjukkan masalah.",
                bad=_names(flagged),
                verb="shows" if len(flagged) == 1 else "show",
            )
        )
    options = [
        _opt(
            "A",
            ("Run the sampler longer", "Jalankan sampler lebih lama"),
            (
                "R-hat is a bit high or the effective sample size is low, with no divergences.",
                "R-hat sedikit tinggi atau ukuran sampel efektif rendah, tanpa divergensi.",
            ),
            ("More reliable averages and intervals.", "Rata-rata dan interval yang lebih andal."),
            (
                "More computing time; it does not fix a badly shaped model.",
                "Waktu komputasi lebih lama; tidak memperbaiki model yang bentuknya buruk.",
            ),
            code="pm.sample(draws=2000, tune=2000, chains=4)",
        ),
        _opt(
            "B",
            ("Raise target_accept", "Naikkan target_accept"),
            ("there are a few divergences.", "ada sedikit divergensi."),
            (
                "Smaller steps that can explore tight regions.",
                "Langkah lebih kecil yang bisa menjelajahi daerah sempit.",
            ),
            (
                "Slower sampling; it often hides the cause rather than fixing it.",
                "Sampling lebih lambat; sering menyembunyikan penyebab, bukan memperbaikinya.",
            ),
            code="pm.sample(target_accept=0.95)",
        ),
        _opt(
            "C",
            ("Reparameterise the model (non-centred form)", "Ubah parameterisasi model (bentuk non-centred)"),
            (
                "divergences remain, or energy or tree-depth checks fail, often in hierarchical models.",
                "divergensi tetap ada, atau pemeriksaan energi atau kedalaman pohon gagal, sering pada model hierarkis.",
            ),
            (
                "Removes the funnel shapes the sampler cannot explore.",
                "Menghilangkan bentuk corong yang tidak bisa dijelajahi sampler.",
            ),
            ("Takes some rewriting of the model.", "Butuh penulisan ulang model."),
            code="# x = mu + sigma * z, with z ~ Normal(0, 1), instead of x ~ Normal(mu, sigma)",
        ),
        _opt(
            "D",
            ("Use more informative priors", "Gunakan prior yang lebih informatif"),
            (
                "the data say little about some parameters, so the sampler wanders over huge ranges.",
                "data hanya sedikit memberi informasi tentang beberapa parameter, sehingga sampler mengembara di rentang "
                "yang sangat lebar.",
            ),
            ("A better-behaved posterior.", "Posterior yang lebih teratur."),
            ("The priors must be justified to readers.", "Prior harus dibenarkan kepada pembaca."),
        ),
    ]
    if "divergences" in by:
        rec = "B"
        why = M(
            "Divergences mean the results can be biased even when R-hat looks fine. Raise target_accept first; if "
            "divergences remain, reparameterise (C) (Betancourt, 2017).",
            "Divergensi berarti hasil bisa bias meski R-hat tampak aman. Naikkan target_accept dulu; jika divergensi "
            "tetap ada, ubah parameterisasi (C) (Betancourt, 2017).",
        )
    elif "energy" in by or "tree_depth" in by:
        rec = "C"
        why = M(
            "Low energy or hitting the tree-depth limit means the posterior has a shape the sampler struggles with; "
            "a non-centred form usually fixes it (Betancourt, 2017).",
            "Energi rendah atau mencapai batas kedalaman pohon berarti posterior punya bentuk yang sulit bagi sampler; "
            "bentuk non-centred biasanya memperbaikinya (Betancourt, 2017).",
        )
    elif "rhat" in by:
        rec = "A"
        why = M(
            "The chains have not yet agreed. Run them longer and look at the trace plots; if a chain is stuck in a "
            "different place, the model may have more than one peak (Vehtari et al., 2021).",
            "Rantai-rantai belum sepakat. Jalankan lebih lama dan lihat plot trace; jika satu rantai terjebak di tempat "
            "lain, model mungkin punya lebih dari satu puncak (Vehtari et al., 2021).",
        )
    else:
        rec = "A"
        why = M(
            "The chains agree but there are too few independent draws for stable intervals; aim for at least 400 "
            "(Vehtari et al., 2021).",
            "Rantai-rantai sepakat tetapi jumlah sampel independen terlalu sedikit untuk interval yang stabil; targetkan "
            "minimal 400 (Vehtari et al., 2021).",
        )
    return Decision(
        issue="bayes_sampling",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Sample again with your change and run pm.bayes.diagnose(idata). Do not report results until every check passes.",
            "Lakukan sampling lagi dengan perubahan Anda dan jalankan pm.bayes.diagnose(idata). Jangan laporkan hasil "
            "sebelum semua pemeriksaan lolos.",
        ),
        sources=["vehtari_rhat", "betancourt", "gelman_workflow"],
    )


def _bayes_fit(results: list[Result], ctx: _Ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = {r.key: r for r in results if r.problem is True}
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    parts = [
        (
            M(
                "{bad} {verb} a problem, while {ok} {ok_verb} fine.",
                "{bad} menunjukkan masalah, sedangkan {ok} aman.",
                bad=_names(flagged),
                verb="shows" if len(flagged) == 1 else "show",
                ok=_names(fine),
                ok_verb="looks" if len(fine) == 1 else "look",
            )
            if status == "mixed"
            else M(
                "{bad} {verb} a problem.",
                "{bad} menunjukkan masalah.",
                bad=_names(flagged),
                verb="shows" if len(flagged) == 1 else "show",
            )
        ),
        M(
            "The posterior predictive check asks whether data simulated from the model look like yours; PSIS-LOO asks "
            "how well it predicts each point and warns when single points dominate (Vehtari et al., 2017).",
            "Pemeriksaan prediktif posterior menanyakan apakah data simulasi dari model mirip data Anda; PSIS-LOO "
            "menanyakan seberapa baik model memprediksi tiap titik dan memberi peringatan bila satu titik mendominasi "
            "(Vehtari et al., 2017).",
        ),
    ]
    options = [
        _opt(
            "A",
            ("Keep the model", "Pertahankan model"),
            ("the checks pass.", "pemeriksaan lolos."),
            ("No extra work.", "Tanpa pekerjaan tambahan."),
            (
                "If the misfit is real, conclusions may not hold.",
                "Jika ketidakcocokan itu nyata, kesimpulan mungkin tidak bertahan.",
            ),
        ),
        _opt(
            "B",
            ("Change the likelihood", "Ganti likelihood"),
            (
                "simulated data do not look like yours, for example too few extreme values.",
                "data simulasi tidak mirip data Anda, misalnya terlalu sedikit nilai ekstrem.",
            ),
            (
                "A model that reproduces the data, such as Student-t for outliers or negative binomial for spread-out counts.",
                "Model yang mampu mereproduksi data, misalnya Student-t untuk pencilan atau binomial negatif untuk data "
                "cacah yang menyebar.",
            ),
            ("A new model to fit and check.", "Model baru yang harus diestimasi dan diperiksa."),
        ),
        _opt(
            "C",
            (
                "Use K-fold cross-validation for the comparison",
                "Gunakan validasi silang K-fold untuk perbandingan",
            ),
            (
                "only PSIS-LOO warns, because a few points have high Pareto k.",
                "hanya PSIS-LOO yang memberi peringatan, karena beberapa titik punya Pareto k tinggi.",
            ),
            ("A reliable estimate of predictive fit.", "Estimasi kecocokan prediksi yang andal."),
            ("Refits the model K times.", "Mengestimasi ulang model sebanyak K kali."),
        ),
    ]
    if "ppc" in by:
        rec = "B"
        why = M(
            "The model cannot reproduce key features of your data, so its conclusions may not hold. Change the part "
            "of the model that describes the data (Gelman et al., 2020).",
            "Model tidak bisa mereproduksi ciri utama data Anda, jadi kesimpulannya mungkin tidak bertahan. Ubah bagian "
            "model yang menggambarkan data (Gelman et al., 2020).",
        )
    else:
        rec = "C"
        why = M(
            "The model reproduces the data, but a few points have high Pareto k, so the PSIS-LOO estimate is not "
            "reliable; K-fold cross-validation is (Vehtari et al., 2017).",
            "Model mampu mereproduksi data, tetapi beberapa titik punya Pareto k tinggi, sehingga estimasi PSIS-LOO tidak "
            "andal; validasi silang K-fold andal (Vehtari et al., 2017).",
        )
    return Decision(
        issue="bayes_fit",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Apply your choice and run pm.bayes.diagnose(idata) again.",
            "Terapkan pilihan Anda dan jalankan pm.bayes.diagnose(idata) lagi.",
        ),
        sources=["vehtari_loo", "gelman_workflow"],
    )


_HANDLERS = {
    "multicollinearity": _multicollinearity,
    "heteroskedasticity": _heteroskedasticity,
    "normality": _normality,
    "autocorrelation": _autocorrelation,
    "functional_form": _functional_form,
    "influence": _influence,
    "binary": _binary,
    "count": _count,
    "panel": _panel,
    "iv": _iv,
    "cointegration": _cointegration,
    "bayes_sampling": _bayes_sampling,
    "bayes_fit": _bayes_fit,
}

# Families added in 0.4.0 (reliability, mediation, moderation, context) live in their own module.
from ._advice_more import register as _register_more  # noqa: E402

_register_more(_KEY_FAMILY, ORDER, _HANDLERS)
# Families added in 0.4.0: survival, research designs, spatial and PPML.
_register_designs(_KEY_FAMILY, ORDER, _HANDLERS)
# Added in 0.4.0: ordered, multinomial, censored, selection, proportion, zero-count, GEE and
# random effects families.
from ._advice_limited import register as _register_limited  # noqa: E402

_register_limited(_KEY_FAMILY, ORDER, _HANDLERS)
# Families added in 0.4.0: time series, systems, dynamic panels, frontiers and curve fitting.
_register_ts(_KEY_FAMILY, ORDER, _HANDLERS)


# ---------------------------------------------------------------------------------------------------
# Collecting results
# ---------------------------------------------------------------------------------------------------


def _is_model(obj) -> bool:
    if hasattr(obj, "params") and hasattr(obj, "model"):
        return True
    from ._registry import extra_kind

    return extra_kind(obj) is not None


def _results_for_model(model, alpha: float, time_series: bool) -> tuple[list[Result], list[str]]:
    from .models import explain, model_kind
    from .normality import normality_tests

    rep = explain(model, alpha=alpha, time_series=time_series)
    results = list(rep.results)
    notes = list(rep.notes)
    if model_kind(model) == "ols":
        norm = normality_tests(model, alpha=alpha)
        results += norm.results
        notes += norm.notes[:1]
    return results, notes


def _results_for_series(x, name: str, alpha: float, time_series: bool) -> tuple[list[Result], list[str]]:
    from .normality import normality_tests
    from .stationarity import stationarity

    results: list[Result] = []
    notes: list[str] = []
    if time_series:
        st = stationarity(x, alpha=alpha)
        for r in st.results:
            r.details.setdefault("series", name)
        results += st.results
    else:
        norm = normality_tests(x, alpha=alpha)
        values = np.asarray(
            pd.to_numeric(pd.Series(np.asarray(x).ravel()), errors="coerce").dropna(), dtype=float
        )
        for r in norm.results:
            r.details.setdefault("all_positive", bool(values.size and np.all(values > 0)))
        results += norm.results
        notes += norm.notes[:1]
    return results, notes


def _results_for_frame(df: pd.DataFrame, alpha: float, time_series: bool) -> tuple[list[Result], list[str]]:
    from .cointegration import engle_granger, johansen
    from .multicollinearity import vif

    num = df.select_dtypes("number")
    results: list[Result] = []
    notes: list[str] = []
    if time_series:
        for c in num.columns:
            r, n = _results_for_series(num[c], str(c), alpha, True)
            results += r
            notes += n
        if num.shape[1] == 2:
            try:
                results.append(engle_granger(num.iloc[:, 0], num.iloc[:, 1], alpha=alpha))
            except ValueError as err:
                notes.append(f"Engle-Granger was skipped: {err}")
        if 2 <= num.shape[1] <= 12:
            try:
                results.append(johansen(num, alpha=alpha))
            except (ValueError, np.linalg.LinAlgError) as err:
                notes.append(f"Johansen was skipped: {err}")
    elif num.shape[1] >= 2:
        results.append(vif(num))
    return results, notes


def _collect(obj, alpha: float, time_series: bool, model) -> tuple[list[Result], list[str], Any]:
    """Turn whatever the user passed into a flat list of results (and the model, if one is found)."""
    from ._methods_core import is_method
    from .bayes import _is_inference_data
    from .bayes import diagnose as bayes_diagnose

    results: list[Result] = []
    notes: list[str] = []
    found_model = model
    items = list(obj) if isinstance(obj, (list, tuple)) else [obj]
    panel_fe = [m for m in items if _is_model(m) and _kind(m) == "panel_fe"]
    panel_re = [m for m in items if _is_model(m) and _kind(m) == "panel_re"]
    for item in items:
        if isinstance(item, Result):
            results.append(item)
        elif isinstance(item, Report):
            results += item.results
            # Mediation and moderation reports carry their main findings separately from the checks.
            results += list(getattr(item, "findings", []))
            notes += item.notes
        elif is_method(item):
            rep = item._pm_report(alpha=alpha, checks=True)
            results += rep.results
            notes += rep.notes
        elif _is_inference_data(item):
            rep = bayes_diagnose(item)
            results += rep.results
            notes += rep.notes
        elif _is_model(item):
            r, n = _results_for_model(item, alpha, time_series)
            results += r
            notes += n
            if found_model is None and _kind(item) not in ("panel_re",):
                found_model = item
        elif isinstance(item, pd.DataFrame):
            r, n = _results_for_frame(item, alpha, time_series)
            results += r
            notes += n
        elif isinstance(item, pd.Series) or (isinstance(item, np.ndarray) and item.ndim == 1):
            name = str(item.name) if isinstance(item, pd.Series) and item.name is not None else "the series"
            r, n = _results_for_series(item, name, alpha, time_series)
            results += r
            notes += n
        else:
            raise TypeError(
                "advise() takes a fitted model, a Report or Result from plainmetrics, a list of them, posterior "
                f"samples (InferenceData), a pandas Series or a DataFrame; got {type(item).__name__}."
            )
    if panel_fe and panel_re:
        from .panel import hausman

        try:
            results.append(hausman(panel_fe[0], panel_re[0], alpha=alpha))
        except ValueError as err:
            notes.append(f"Hausman was skipped: {err}")
    # The same test can arrive twice (for example Jarque-Bera from two reports); keep the first.
    seen = set()
    unique = []
    for res in results:
        sig = (
            res.test,
            None if res.statistic is None else round(res.statistic, 10),
            res.details.get("series"),
        )
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(res)
    return unique, list(dict.fromkeys(notes)), found_model


def _kind(model) -> str:
    from .models import model_kind

    try:
        return model_kind(model)
    except Exception:  # noqa: BLE001
        return "other"


def advise(
    obj,
    *,
    model=None,
    time_series: bool = False,
    goal: str = "explain",
    alpha: float = 0.05,
    context=None,
) -> DecisionReport:
    """Weigh all the check results together and say what to do, family by family.

    When checks disagree (two normality tests pass and one fails, only two
    predictors have a high VIF, ADF and KPSS point different ways), this
    explains the options (A, B, C...), when each one fits, what it gains and
    what it costs, which one suits your data and why, and the textbook or
    article the advice comes from.

    Parameters
    ----------
    obj : fitted model, Report, Result, list, InferenceData, Series or DataFrame
        What to advise on.

        - A fitted model (statsmodels, linearmodels, IV): its checks are run
          first (as :func:`plainmetrics.explain` does, plus all six normality
          tests for OLS).
        - A :class:`Report` or :class:`Result`, or a list of them: the
          advisor weighs the results you already have.
        - A list holding a fixed effects and a random effects model: the
          Hausman test is run too.
        - Bayesian posterior samples: the Bayesian checks are run.
        - An analysis from plainmetrics, such as :func:`plainmetrics.pls_sem`,
          :func:`plainmetrics.multilevel` or :func:`plainmetrics.cfa`: its own
          checks are weighed.
        - A Series: normality checks, or stationarity checks with
          ``time_series=True``.
        - A DataFrame: VIF of its columns, or with ``time_series=True``,
          stationarity of each column and cointegration tests.
    model : fitted model, optional
        The model behind the results you pass, so the advice can use its
        p-values, sample size and outcome. Not needed when ``obj`` is the model.
    time_series : bool, default False
        Set True if rows are in time order.
    goal : {"explain", "predict"}, default "explain"
        "explain" if you want to read single effects, "predict" if you care
        about predictions. Overlapping predictors, for example, harm the first
        but not the second.
    alpha : float, default 0.05
    context : Context, optional
        Your field and variable roles (see :func:`plainmetrics.context`). The advice then judges effect
        sizes against your field, treats overlap among control variables as harmless, and suggests the
        analyses your design calls for (for example testing a named mediator).

    Returns
    -------
    DecisionReport
        ``print(report)`` shows every decision. ``report.decisions`` holds one
        :class:`Decision` per family that needs one; ``report.mixed`` only those
        with mixed results; ``report.decision("normality")`` one by name.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> model = smf.ols("TOTEMP ~ GNP + POP + YEAR + ARMED", data=df).fit()  # doctest: +SKIP
    >>> print(pm.advise(model))  # doctest: +SKIP
    >>> pm.advise(model).decision("multicollinearity").recommended  # doctest: +SKIP
    'B'
    """
    alpha = check_alpha(alpha)
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}; got {goal!r}.")
    if model is not None and not _is_model(model):
        raise TypeError("model= must be a fitted model, for example smf.ols('y ~ x', data=df).fit().")
    results, notes, found = _collect(obj, alpha, time_series, model)
    if context is not None:
        from .context import Context

        if not isinstance(context, Context):
            raise TypeError("context= must come from pm.context(...).")
        if found is not None:
            have = {r.key for r in results}
            results += [r for r in context.findings_for_model(found) if r.key not in have]
    groups: dict[str, list[Result]] = {}
    for r in results:
        fam = family_of(r)
        if fam is not None:
            groups.setdefault(fam, []).append(r)
    flags = {fam: any(r.problem is True for r in rs) for fam, rs in groups.items()}
    n = None
    if found is not None and getattr(found, "nobs", None) is not None:
        n = int(found.nobs)
    ctx = _Ctx(
        model=found,
        kind=_kind(found) if found is not None else "",
        n=n,
        alpha=alpha,
        goal=goal,
        time_series=time_series or any(f in groups for f in ("autocorrelation",)),
        flags=flags,
        groups=groups,
    )
    decisions: list[Decision] = []
    clear: list[str] = []
    from ._methods_core import ADVICE_HANDLERS, ADVICE_ORDER

    for fam in [*ORDER, *ADVICE_ORDER]:
        if fam not in groups:
            continue
        if fam == "stationarity":
            got = _stationarity(groups[fam], ctx)
            if got:
                decisions += got
            else:
                clear.append(fam)
            continue
        handler = _HANDLERS.get(fam) or ADVICE_HANDLERS[fam]
        d = handler(groups[fam], ctx)
        if d is None or d == []:
            clear.append(fam)
        elif isinstance(d, list):
            decisions += d
        else:
            decisions.append(d)
    if context is not None:
        from ._advice_more import adapt_to_context

        adapt_to_context(decisions, context)
    if "panel" in groups and any(r.key == "hausman" for r in groups["panel"]):
        notes = [x for x in notes if "pm.hausman(fixed, random)" not in x]
    if not results:
        notes.append("No checks were found to weigh.")
    title = "Decision advisor"
    return DecisionReport(title=title, results=results, notes=notes, decisions=decisions, clear=clear)
