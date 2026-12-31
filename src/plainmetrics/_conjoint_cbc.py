"""Choice-based conjoint (CBC) with McFadden's conditional logit. Private; use ``pm.choice_conjoint``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _conjoint_report as R
from ._compat import check_alpha
from ._conjoint_core import Coder, LogitFit, check_coding, check_frame, clogit
from ._conjoint_report import ReportMixin, SimulationResult, fmt, pct
from ._methods_core import BiResult, MethodReport, Section, Text, bi_result
from ._result import format_p


@dataclass(repr=False)
class ChoiceConjointResult(ReportMixin):
    """A fitted choice-based conjoint analysis (from :func:`plainmetrics.choice_conjoint`).

    Attributes
    ----------
    choice, attributes, choice_set, respondent, price, coding : as given.
    levels : dict
        Levels of each attribute in the order used (for a linear attribute, its distinct values).
    linear : list of str
        Attributes entered as numbers with one coefficient (price always is).
    n_sets, n_respondents, n_alternatives : int, int, float
        Choice sets used for estimation, respondents, and mean alternatives per set.
    coefficients : DataFrame
        Coefficient, model-based ``se``, cluster-robust ``se_robust`` (when ``respondent`` is given), and the
        z, p and confidence interval from the standard error in use (``robust``).
    partworths : DataFrame
        Part-worth of every level, with standard error and confidence interval.
    importance : Series
        Importance in percent (range share of the whole-sample part-worths; for a linear attribute,
        abs(coefficient) x (largest - smallest value)).
    wtp : DataFrame or None
        Willingness to pay (WTP = -change in utility / price coefficient) with delta-method standard error and
        confidence interval: each level against the first level of its attribute, and one unit more of each
        linear attribute. ``None`` without a numeric price.
    fit_stats : dict
        ``loglik``, ``loglik0`` (all alternatives equally likely), ``lr``, ``lr_df``, ``lr_p``, ``rho2``
        (McFadden pseudo R2), ``adj_rho2``, ``aic``, ``bic``, ``hit_rate``, ``chance_rate``, ``iterations``,
        ``converged``.
    holdout_stats : dict or None
        ``n_sets``, ``hit_rate``, ``chance_rate`` and ``loglik`` on the holdout choice sets.
    robust : bool
        True when confidence intervals use cluster-robust standard errors (clustered by respondent).
    none : str or None
        The column that marks the "none of these" alternative; the ``none`` row of ``coefficients`` is its
        constant.
    """

    choice: str
    attributes: list[str]
    choice_set: str
    respondent: str | None
    price: str | None
    coding: str
    levels: dict[str, list[Any]]
    linear: list[str]
    n_sets: int
    n_respondents: int
    n_alternatives: float
    coefficients: pd.DataFrame
    partworths: pd.DataFrame
    importance: pd.Series
    wtp: pd.DataFrame | None
    fit_stats: dict[str, float]
    holdout_stats: dict[str, float] | None
    robust: bool
    alpha: float
    ordered: dict[str, str] = field(default_factory=dict)
    none: str | None = None
    _coder: Coder | None = None
    _fit: LogitFit | None = None
    _cov: np.ndarray | None = None
    _frame: pd.DataFrame | None = None
    _X: np.ndarray | None = None
    _tasks_per_resp: float = 0.0

    def __repr__(self) -> str:
        return (
            f"<ChoiceConjointResult: {self.n_sets} choice sets, {self.n_respondents} respondent(s), "
            f"{len(self.attributes)} attributes>"
        )

    @property
    def coder(self) -> Coder:
        assert self._coder is not None  # noqa: S101
        return self._coder

    @property
    def params(self) -> pd.Series:
        """The coefficients as a Series."""
        return self.coefficients["coef"]

    @property
    def cov(self) -> pd.DataFrame:
        """Covariance matrix of the coefficients in use (cluster-robust when ``robust``)."""
        assert self._cov is not None  # noqa: S101
        return pd.DataFrame(self._cov, index=self.coefficients.index, columns=self.coefficients.index)

    def partworths_of(self, attribute: str) -> pd.DataFrame:
        if attribute not in self.attributes:
            raise KeyError(f"No attribute {attribute!r}. Attributes: {', '.join(self.attributes)}.")
        return self.partworths[self.partworths.attribute == attribute].reset_index(drop=True)

    def utility(self, profiles: Any) -> pd.Series:
        """Total utility of any profiles (relative; only differences between profiles matter)."""
        if isinstance(profiles, dict) and all(a in profiles for a in self.attributes):
            profiles = [profiles]
        frame = R.product_frame(profiles, self.attributes)
        Z = self.coder.encode(frame, "profiles")
        b = self.params.to_numpy()[: self.coder.n_params]
        return pd.Series(Z @ b, index=frame.index, name="utility")

    def simulate(
        self,
        products: Any,
        rules: str | list[str] | tuple[str, ...] = ("logit", "first_choice"),
        scale: float = 1.0,
        include_none: bool = False,
    ) -> SimulationResult:
        """Market simulator: predicted share of each product.

        ``"logit"`` is the share the conditional logit predicts (with a delta-method confidence interval);
        ``"first_choice"`` gives everything to the product with the highest utility. ``scale`` multiplies the
        utilities in the logit rule (1 = as estimated). With ``include_none=True`` (needs ``none=`` in the
        model) a "none" alternative is added, so the shares include people who would buy nothing.
        """
        rules_ = R.check_rules(rules, ("logit", "first_choice"))
        if not scale > 0:
            raise ValueError(f"scale must be a positive number; got {scale!r}.")
        frame = R.product_frame(products, self.attributes)
        Z = self.coder.encode(frame, "products")
        b = self.params.to_numpy()
        if self.none is not None:
            Z = np.column_stack([Z, np.zeros(len(Z))])
        if include_none:
            if self.none is None:
                raise ValueError(
                    "include_none=True needs a model fitted with none= (a 'none of these' option)."
                )
            Z = np.vstack([Z, np.eye(len(b))[-1]])
            frame = pd.concat([frame, pd.DataFrame([dict.fromkeys(self.attributes, "-")], index=["none"])])
        u = Z @ b
        out = pd.DataFrame(index=frame.index)
        out["utility"] = u
        used: dict[str, int] = {}
        if "logit" in rules_:
            v = scale * u
            e = np.exp(v - v.max())
            s = e / e.sum()
            J = scale * (np.diag(s) - np.outer(s, s)) @ Z
            assert self._cov is not None  # noqa: S101
            se = np.sqrt(np.clip(np.diag(J @ self._cov @ J.T), 0, None))
            z = float(stats.norm.ppf(1 - self.alpha / 2))
            out["logit"] = 100 * s
            out["logit_se"] = 100 * se
            out["logit_ci_low"] = 100 * np.clip(s - z * se, 0, 1)
            out["logit_ci_high"] = 100 * np.clip(s + z * se, 0, 1)
            used["logit"] = self.n_respondents
        if "first_choice" in rules_:
            out["first_choice"] = R.first_choice_shares(u.reshape(1, -1))
            used["first_choice"] = self.n_respondents
        notes: list[Text] = [
            (
                f"The logit confidence intervals ({int(round((1 - self.alpha) * 100))}%) come from the delta method "
                "and the uncertainty of the coefficients.",
                f"Selang kepercayaan logit ({int(round((1 - self.alpha) * 100))}%) berasal dari metode delta dan "
                "ketidakpastian koefisien.",
            )
        ]
        return SimulationResult(
            products=frame,
            shares=out,
            rules=rules_,
            n_respondents=self.n_respondents,
            n_used=used,
            scale=scale,
            individual=False,
            kind="choice",
            alpha=self.alpha,
            notes=notes,
        )

    def plot(self, kind: str = "partworths", ax: Any = None) -> Any:
        """``"partworths"`` (bars with confidence intervals), ``"importance"`` or ``"wtp"``."""
        from ._conjoint_plots import plot_importance, plot_partworths, plot_wtp

        if kind == "partworths":
            return plot_partworths(
                self.partworths, [a for a in self.attributes if a not in self.linear] or self.attributes
            )
        if kind == "importance":
            return plot_importance(self.importance.to_frame("aggregate"), ax=ax)
        if kind == "wtp":
            if self.wtp is None:
                raise ValueError("Willingness to pay needs price= (a numeric price column).")
            return plot_wtp(self.wtp, ax=ax)
        raise ValueError(f"kind must be 'partworths', 'importance' or 'wtp'; got {kind!r}.")

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph, in English or Bahasa Indonesia."""
        from ._methods_core import pick

        fs = self.fit_stats
        order = self.importance.sort_values(ascending=False)
        ranking = ", ".join(f"{a} ({pct(v)})" for a, v in order.items())
        se_en = " with standard errors clustered by respondent" if self.robust else ""
        se_id = " dengan galat baku yang dikelompokkan per responden" if self.robust else ""
        en = (
            (
                f"A choice-based conjoint analysis was estimated with McFadden's conditional logit{se_en}, using "
                f"{self.n_sets} choice sets from {self.n_respondents} respondents. The model fitted clearly better than "
                f"chance (likelihood-ratio chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p {format_p(fs['lr_p']) if fs['lr_p'] < 0.001 else '= ' + format_p(fs['lr_p'])}; "
                f"McFadden pseudo R2 = {fmt(fs['rho2'], 3)}; hit rate {pct(100 * fs['hit_rate'])} against "
                f"{pct(100 * fs['chance_rate'])} by chance). Attribute importance: {ranking}."
            )
            if fs["lr_p"] < self.alpha
            else (
                f"A choice-based conjoint analysis was estimated with McFadden's conditional logit{se_en}, using "
                f"{self.n_sets} choice sets from {self.n_respondents} respondents. The model did not fit better than "
                f"chance (likelihood-ratio chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p = {format_p(fs['lr_p'])})."
            )
        )
        id_ = (
            (
                f"Analisis konjoin berbasis pilihan diestimasi dengan conditional logit McFadden{se_id}, menggunakan "
                f"{self.n_sets} set pilihan dari {self.n_respondents} responden. Model jelas lebih baik daripada "
                f"kebetulan (rasio likelihood chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p {format_p(fs['lr_p']) if fs['lr_p'] < 0.001 else '= ' + format_p(fs['lr_p'])}; "
                f"pseudo R2 McFadden = {fmt(fs['rho2'], 3)}; hit rate {pct(100 * fs['hit_rate'])} dibanding "
                f"{pct(100 * fs['chance_rate'])} secara kebetulan). Kepentingan atribut: {ranking}."
            )
            if fs["lr_p"] < self.alpha
            else (
                f"Analisis konjoin berbasis pilihan diestimasi dengan conditional logit McFadden{se_id}, menggunakan "
                f"{self.n_sets} set pilihan dari {self.n_respondents} responden. Model tidak lebih baik daripada "
                f"kebetulan (rasio likelihood chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p = {format_p(fs['lr_p'])})."
            )
        )
        if self.wtp is not None and fs["lr_p"] < self.alpha:
            w = self.wtp.iloc[0]
            en += (
                f" Willingness to pay was computed as minus the ratio of each coefficient to the price coefficient, "
                f"with delta-method confidence intervals (e.g. {w['term']}: {fmt(w['wtp'])}, "
                f"{int(round((1 - self.alpha) * 100))}% CI {fmt(w['ci_low'])} to {fmt(w['ci_high'])})."
            )
            id_ += (
                f" Kesediaan membayar (WTP) dihitung sebagai minus rasio tiap koefisien terhadap koefisien harga, "
                f"dengan selang kepercayaan metode delta (misalnya {w['term']}: {fmt(w['wtp'])}, "
                f"CI {int(round((1 - self.alpha) * 100))}% {fmt(w['ci_low'])} sampai {fmt(w['ci_high'])})."
            )
        return pick((en, id_), language)

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        alpha = check_alpha(alpha)
        tables: dict[str, pd.DataFrame] = {
            "coefficients": self.coefficients,
            "partworths": self.partworths,
            "importance": self.importance.to_frame("importance"),
        }
        if self.wtp is not None:
            tables["wtp"] = self.wtp
        return MethodReport(
            title="Checks for the choice-based conjoint",
            title_id="Pemeriksaan konjoin berbasis pilihan",
            results=list(_cbc_checks(self, alpha)) if checks else [],
            notes=[],
            method=(
                "Choice-based conjoint (conditional logit)",
                "Konjoin berbasis pilihan (conditional logit)",
            ),
            about=(
                "In choice-based conjoint, people pick one product from each small set of products, as in a "
                "shop. McFadden's (1974) conditional logit finds the part-worths that best explain the choices: "
                "the chance of picking a product rises with its total utility (Louviere & Woodworth, 1983).",
                "Pada konjoin berbasis pilihan, responden memilih satu produk dari setiap set kecil produk, seperti "
                "di toko. Conditional logit McFadden (1974) mencari part-worth yang paling menjelaskan pilihan "
                "tersebut: peluang memilih suatu produk naik seiring utilitas totalnya (Louviere & Woodworth, 1983).",
            ),
            sections=_cbc_sections(self),
            tables=tables,
            fitted=self,
        )


# ---------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------


def _cbc_sections(fit: ChoiceConjointResult) -> list[Section]:
    c = fit.coder
    ci = int(round((1 - fit.alpha) * 100))
    cat = [a for a in fit.attributes if a not in fit.linear]
    lines: list[Text | Any] = [
        (
            f"{fit.n_sets} choice sets from {fit.n_respondents} respondent(s), {fmt(fit.n_alternatives, 1)} "
            "alternatives per set on average.",
            f"{fit.n_sets} set pilihan dari {fit.n_respondents} responden, rata-rata {fmt(fit.n_alternatives, 1)} "
            "alternatif per set.",
        )
    ]
    if cat:
        lv = "; ".join(f"{a}: {', '.join(str(v) for v in c.levels[a])}" for a in cat)
        lines.append((f"Attributes with levels: {lv}.", f"Atribut dengan level: {lv}."))
    if fit.none is not None:
        lines.append(
            (
                f"Each set also offered 'none of these' (column {fit.none}); the 'none' constant measures how "
                "attractive choosing nothing was.",
                f"Setiap set juga menawarkan pilihan 'tidak satu pun' (kolom {fit.none}); konstanta 'none' mengukur "
                "seberapa menarik pilihan untuk tidak membeli apa pun.",
            )
        )
    if fit.linear:
        lines.append(
            (
                f"Entered as numbers (one coefficient each, utility changes by the same amount per unit): "
                f"{', '.join(fit.linear)}.",
                f"Dimasukkan sebagai angka (satu koefisien, utilitas berubah sama besar per satuan): "
                f"{', '.join(fit.linear)}.",
            )
        )
    if cat:
        if fit.coding == "effects":
            lines.append(
                (
                    "Effects coding: the part-worths of each attribute add up to zero, so they are relative to the "
                    "attribute's average level.",
                    "Effects coding: part-worth tiap atribut berjumlah nol, jadi nilainya relatif terhadap rata-rata "
                    "level atribut tersebut.",
                )
            )
        else:
            lines.append(
                (
                    "Dummy coding: the first level of each attribute is the baseline (0).",
                    "Dummy coding: level pertama tiap atribut menjadi pembanding (0).",
                )
            )
    lines.append(
        (
            "Only differences in utility matter in a choice model, so there is no constant."
            + (
                f" Standard errors are clustered by {fit.respondent}, because each person made several choices."
                if fit.robust
                else " Standard errors treat every choice as independent."
            ),
            "Dalam model pilihan hanya selisih utilitas yang berarti, jadi tidak ada konstanta."
            + (
                f" Galat baku dikelompokkan menurut {fit.respondent}, karena setiap orang membuat beberapa pilihan."
                if fit.robust
                else " Galat baku menganggap setiap pilihan independen."
            ),
        )
    )
    secs = [Section(title=("What was analysed", "Apa yang dianalisis"), lines=lines)]
    co = fit.coefficients
    cl: list[Text | Any] = []
    owner: dict[str, str] = {}
    for a in fit.attributes:
        for j in c.attribute_cols(a):
            owner[c.columns[j]] = a
    for name, row in co.iterrows():
        sig = row["p"] < fit.alpha
        word = ("raises", "menaikkan") if row["coef"] > 0 else ("lowers", "menurunkan")
        if str(name) == "none":
            base = (
                ("an average product", "produk rata-rata")
                if fit.coding == "effects"
                else (
                    "the product made of every first level",
                    "produk yang tersusun dari semua level pertama",
                )
            )
            word_n = ("more", "lebih") if row["coef"] > 0 else ("less", "kurang")
            cl.append(
                (
                    f"none: {fmt(row['coef'], 3)} ({ci}% CI {fmt(row['ci_low'], 3)} to {fmt(row['ci_high'], 3)}); "
                    + (
                        f"choosing nothing is clearly {word_n[0]} attractive than {base[0]}."
                        if sig
                        else f"choosing nothing is about as attractive as {base[0]}."
                    ),
                    f"none: {fmt(row['coef'], 3)} (CI {ci}% {fmt(row['ci_low'], 3)} sampai {fmt(row['ci_high'], 3)}); "
                    + (
                        f"tidak memilih apa pun jelas {word_n[1]} menarik dibanding {base[1]}."
                        if sig
                        else f"tidak memilih apa pun kira-kira sama menariknya dengan {base[1]}."
                    ),
                )
            )
            continue
        a = owner[str(name)]
        if a in fit.linear:
            than = (" with each extra unit", " untuk setiap tambahan satu satuan")
        elif fit.coding == "effects":
            than = (" compared with the average level", " dibanding rata-rata level")
        else:
            than = (f" compared with {c.levels[a][0]}", f" dibanding {c.levels[a][0]}")
        cl.append(
            (
                f"{name}: {fmt(row['coef'], 3)} ({ci}% CI {fmt(row['ci_low'], 3)} to {fmt(row['ci_high'], 3)}, "
                f"p {'< 0.001' if row['p'] < 0.001 else '= ' + format_p(row['p'])}); "
                + (
                    f"it clearly {word[0]} the chance of being chosen{than[0]}."
                    if sig
                    else "no clear effect."
                ),
                f"{name}: {fmt(row['coef'], 3)} (CI {ci}% {fmt(row['ci_low'], 3)} sampai {fmt(row['ci_high'], 3)}, "
                f"p {'< 0.001' if row['p'] < 0.001 else '= ' + format_p(row['p'])}); "
                + (f"jelas {word[1]} peluang dipilih{than[1]}." if sig else "efeknya tidak jelas."),
            )
        )
    secs.append(
        Section(
            title=("Coefficients", "Koefisien"),
            lines=cl,
            table=co,
            table_id_columns={
                "coef": "koef",
                "se_robust": "SE robust",
                "ci_low": "CI bawah",
                "ci_high": "CI atas",
            },
        )
    )
    if cat:
        pw = fit.partworths[fit.partworths.attribute.isin(cat)]
        pl = R.partworth_lines(pw, cat, ("units of utility", "satuan utilitas"))
        pl.append(
            (
                "A part-worth is on the logit scale: a difference of 1 multiplies the odds of choosing one product "
                "over another by about 2.7 (e to the power 1).",
                "Part-worth berada pada skala logit: selisih 1 mengalikan peluang relatif (odds) memilih satu produk "
                "dibanding yang lain sekitar 2,7 kali (e pangkat 1).",
            )
        )
        secs.append(
            Section(
                title=("Part-worths", "Part-worth"),
                lines=pl,
                table=pw.set_index(["attribute", "level"]),
                table_id_columns=R.PW_ID,
            )
        )
    order = fit.importance.sort_values(ascending=False)
    secs.append(
        Section(
            title=("Attribute importance (%)", "Kepentingan atribut (%)"),
            lines=[
                (
                    "Importance is each attribute's range of utility (best minus worst level, or for a number, "
                    "coefficient x its range) as a share of the total. It comes from the whole-sample model; a choice "
                    "model gives no part-worths per person without hierarchical Bayes.",
                    "Kepentingan adalah rentang utilitas tiap atribut (level terbaik dikurangi terburuk, atau untuk "
                    "angka, koefisien x rentangnya) sebagai bagian dari total. Nilai ini berasal dari model seluruh "
                    "sampel; model pilihan tidak memberi part-worth per orang tanpa hierarchical Bayes.",
                ),
                (
                    f"Ranking: {', '.join(f'{a} {pct(v)}' for a, v in order.items())}.",
                    f"Urutan: {', '.join(f'{a} {pct(v)}' for a, v in order.items())}.",
                ),
            ],
            table=fit.importance.to_frame("importance"),
            table_id_columns={"importance": "kepentingan"},
            digits=2,
        )
    )
    if fit.wtp is not None:
        wl: list[Text | Any] = [
            (
                f"Willingness to pay (WTP) turns utility into money: WTP = -(change in utility) / (price "
                f"coefficient), in the units of {fit.price}. A negative value is how much cheaper an option would "
                f"have to be for people to accept the change. The {ci}% intervals use the delta method (Hensher et "
                "al., 2015).",
                f"Kesediaan membayar (WTP, willingness to pay) mengubah utilitas menjadi uang: WTP = -(perubahan "
                f"utilitas) / (koefisien harga), dalam satuan {fit.price}. Nilai negatif menunjukkan seberapa lebih "
                f"murah suatu opsi agar orang mau menerima perubahan itu. Selang {ci}% memakai metode delta (Hensher "
                "dkk., 2015).",
            )
        ]
        for _, w in fit.wtp.iterrows():
            wl.append(
                (
                    f"{w['term']}: {fmt(w['wtp'])} ({ci}% CI {fmt(w['ci_low'])} to {fmt(w['ci_high'])}).",
                    f"{w['term']}: {fmt(w['wtp'])} (CI {ci}% {fmt(w['ci_low'])} sampai {fmt(w['ci_high'])}).",
                )
            )
        secs.append(
            Section(
                title=("Willingness to pay", "Kesediaan membayar"),
                lines=wl,
                table=fit.wtp.set_index("term"),
                table_id_columns={"se": "SE", "ci_low": "CI bawah", "ci_high": "CI atas"},
            )
        )
    fs = fit.fit_stats
    secs.append(
        Section(
            title=("How well the model fits", "Seberapa cocok modelnya"),
            lines=[
                (
                    f"Log-likelihood {fmt(fs['loglik'])} against {fmt(fs['loglik0'])} if every alternative were "
                    f"equally likely: likelihood-ratio chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, "
                    f"p {'< 0.001' if fs['lr_p'] < 0.001 else '= ' + format_p(fs['lr_p'])}.",
                    f"Log-likelihood {fmt(fs['loglik'])} dibanding {fmt(fs['loglik0'])} bila semua alternatif sama "
                    f"peluangnya: rasio likelihood chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, "
                    f"p {'< 0.001' if fs['lr_p'] < 0.001 else '= ' + format_p(fs['lr_p'])}.",
                ),
                (
                    f"McFadden pseudo R2 (likelihood ratio index) = {fmt(fs['rho2'], 3)}, adjusted "
                    f"{fmt(fs['adj_rho2'], 3)}. Values of 0.2 to 0.4 already count as an excellent fit for choice "
                    "models (McFadden, 1979); they are much lower than a regression R2.",
                    f"Pseudo R2 McFadden (likelihood ratio index) = {fmt(fs['rho2'], 3)}, disesuaikan "
                    f"{fmt(fs['adj_rho2'], 3)}. Nilai 0,2 sampai 0,4 sudah tergolong sangat baik untuk model pilihan "
                    "(McFadden, 1979); nilainya jauh lebih rendah daripada R2 regresi.",
                ),
                (
                    f"Hit rate: the model's top alternative was the one chosen in {pct(100 * fs['hit_rate'])} of "
                    f"the sets, against {pct(100 * fs['chance_rate'])} by guessing.",
                    f"Hit rate: alternatif teratas menurut model adalah yang dipilih pada {pct(100 * fs['hit_rate'])} "
                    f"set, dibanding {pct(100 * fs['chance_rate'])} bila menebak.",
                ),
                (
                    f"AIC = {fmt(fs['aic'])}, BIC = {fmt(fs['bic'])} (lower is better when comparing models of the "
                    "same choices).",
                    f"AIC = {fmt(fs['aic'])}, BIC = {fmt(fs['bic'])} (makin rendah makin baik saat membandingkan "
                    "model untuk pilihan yang sama).",
                ),
            ],
        )
    )
    if fit.holdout_stats is not None:
        h = fit.holdout_stats
        secs.append(
            Section(
                title=("Holdout validation", "Validasi holdout"),
                lines=[
                    (
                        f"On {int(h['n_sets'])} holdout sets, the model picked the chosen alternative "
                        f"{pct(100 * h['hit_rate'])} of the time (chance {pct(100 * h['chance_rate'])}).",
                        f"Pada {int(h['n_sets'])} set holdout, model menebak alternatif yang dipilih sebanyak "
                        f"{pct(100 * h['hit_rate'])} (kebetulan {pct(100 * h['chance_rate'])}).",
                    )
                ],
            )
        )
    return secs


_HTR_CONJOINT_CBC_FIT: Text = (
    "A small p-value means the attributes explain the choices better than guessing. The hit rate should be well "
    "above the chance rate.",
    "Nilai p yang kecil berarti atribut menjelaskan pilihan lebih baik daripada menebak. Hit rate sebaiknya jauh "
    "di atas peluang kebetulan.",
)

_HTR_CONJOINT_CBC_PRICE: Text = (
    "The price coefficient should be negative (dearer options are chosen less) with a small p-value; only then is "
    "willingness to pay meaningful.",
    "Koefisien harga sebaiknya negatif (opsi yang lebih mahal lebih jarang dipilih) dengan nilai p kecil; hanya "
    "dengan begitu kesediaan membayar bermakna.",
)


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------


def _check_sample(fit: ChoiceConjointResult) -> BiResult:
    c = fit.coder
    cat = [a for a in fit.attributes if a not in fit.linear]
    cmax = max((len(c.levels[a]) for a in cat), default=max(len(c.levels[a]) for a in fit.attributes))
    alts = fit.n_alternatives - (1.0 if fit.none is not None else 0.0)
    value = fit.n_respondents * fit._tasks_per_resp * alts / cmax
    if fit.respondent is None:
        value = fit.n_sets * alts / cmax
    test = ("Enough choices for the design", "Cukup pilihan untuk desainnya")
    checks = (
        "Johnson and Orme's (1996) rule: respondents x tasks x alternatives (not counting 'none') / largest number "
        "of levels should be 500 or more.",
        "Aturan Johnson dan Orme (1996): responden x tugas x alternatif (tanpa pilihan 'none') / jumlah level "
        "terbanyak sebaiknya 500 atau lebih.",
    )
    details = {
        "value": value,
        "respondents": fit.n_respondents,
        "tasks": fit._tasks_per_resp,
        "alternatives": alts,
        "max_levels": cmax,
    }
    ok = value >= 500
    return bi_result(
        key="conjoint_cbc_sample",
        outcome="enough" if ok else "few",
        test=test,
        checks=checks,
        verdict=(
            f"The rule gives {fmt(value, 0)}, {'at or above' if ok else 'below'} 500.",
            f"Aturan itu menghasilkan {fmt(value, 0)}, {'mencapai' if ok else 'di bawah'} 500.",
        ),
        meaning=(
            "Each level is seen in enough choices for stable whole-sample part-worths (Orme, 2010)."
            if ok
            else "Each level is seen in too few choices, so the part-worths may be unstable and their intervals wide.",
            "Setiap level muncul dalam cukup banyak pilihan sehingga part-worth seluruh sampel stabil (Orme, 2010)."
            if ok
            else "Setiap level muncul dalam terlalu sedikit pilihan, sehingga part-worth bisa tidak stabil dan "
            "selangnya lebar.",
        ),
        next_step=(
            "No action needed." if ok else "Collect more respondents or tasks, or use fewer levels.",
            "Tidak perlu tindakan."
            if ok
            else "Kumpulkan lebih banyak responden atau tugas, atau kurangi level.",
        ),
        problem=not ok,
        statistic=value,
        statistic_name="n*t*a/c",
        details=details,
    )


def _check_fit(fit: ChoiceConjointResult, alpha: float) -> BiResult:
    fs = fit.fit_stats
    test = ("Model fit", "Kecocokan model")
    checks = (
        "A test (likelihood ratio) of whether the attributes explain the choices better than pure guessing.",
        "Uji rasio likelihood apakah atribut menjelaskan pilihan lebih baik daripada kebetulan.",
    )
    pv = "< 0.001" if fs["lr_p"] < 0.001 else "= " + format_p(fs["lr_p"])
    details = dict(fs)
    if not fs["converged"]:
        return bi_result(
            key="conjoint_cbc_fit",
            how_to_read=_HTR_CONJOINT_CBC_FIT,
            outcome="not_converged",
            test=test,
            checks=checks,
            verdict=(
                "The estimation did not settle on a stable answer (it did not converge).",
                "Estimasi tidak mencapai jawaban yang stabil (tidak konvergen).",
            ),
            meaning=(
                "Some coefficient may be heading to infinity, usually because a level was always or never chosen.",
                "Sebagian koefisien mungkin menuju tak hingga, biasanya karena suatu level selalu atau tidak pernah dipilih.",
            ),
            next_step=(
                "Look for levels that are always chosen or always rejected, and merge or drop them.",
                "Cari level yang selalu dipilih atau selalu ditolak, lalu gabungkan atau hapus.",
            ),
            problem=True,
            details=details,
        )
    good = fs["lr_p"] < alpha
    return bi_result(
        key="conjoint_cbc_fit",
        how_to_read=_HTR_CONJOINT_CBC_FIT,
        outcome="fits" if good else "no_better",
        test=test,
        checks=checks,
        verdict=(
            f"chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p {pv}; McFadden pseudo R2 = {fmt(fs['rho2'], 3)}; hit rate "
            f"{pct(100 * fs['hit_rate'])} against {pct(100 * fs['chance_rate'])} by chance.",
            f"chi2({int(fs['lr_df'])}) = {fmt(fs['lr'])}, p {pv}; pseudo R2 McFadden = {fmt(fs['rho2'], 3)}; hit rate "
            f"{pct(100 * fs['hit_rate'])} dibanding {pct(100 * fs['chance_rate'])} secara kebetulan.",
        ),
        meaning=(
            "The attributes explain the choices clearly better than guessing."
            if good
            else "The attributes do not explain the choices better than guessing; the part-worths mean little.",
            "Atribut menjelaskan pilihan jauh lebih baik daripada menebak."
            if good
            else "Atribut tidak menjelaskan pilihan lebih baik daripada menebak; part-worth-nya kurang bermakna.",
        ),
        next_step=(
            "No action needed." if good else "Check the coding of the choice column and the design.",
            "Tidak perlu tindakan." if good else "Periksa pengodean kolom pilihan dan desainnya.",
        ),
        problem=not good,
        statistic=fs["lr"],
        p_value=fs["lr_p"],
        alpha=alpha,
        statistic_name="LR chi2",
        details=details,
    )


def _check_price(fit: ChoiceConjointResult, alpha: float) -> BiResult:
    test = ("Price coefficient and willingness to pay", "Koefisien harga dan kesediaan membayar")
    checks = (
        "Whether willingness to pay can be worked out: it needs a numeric price with a clear negative effect.",
        "Apakah kesediaan membayar dapat dihitung: perlu harga berupa angka dengan efek negatif yang jelas.",
    )
    if fit.price is None:
        return bi_result(
            key="conjoint_cbc_price",
            how_to_read=_HTR_CONJOINT_CBC_PRICE,
            outcome="no_price",
            test=test,
            checks=checks,
            verdict=(
                "No numeric price was given (price=), so willingness to pay was not computed.",
                "Tidak ada harga berupa angka (price=), jadi kesediaan membayar tidak dihitung.",
            ),
            meaning=(
                "Part-worths cannot be turned into money without a price coefficient.",
                "Part-worth tidak bisa diubah menjadi uang tanpa koefisien harga.",
            ),
            next_step=(
                "If the design has a price attribute with numeric values, pass price='column'.",
                "Bila desain memiliki atribut harga dengan nilai angka, isi price='nama_kolom'.",
            ),
            problem=None,
        )
    row = fit.coefficients.loc[fit.price]
    b, p = float(row["coef"]), float(row["p"])
    details = {"coef": b, "p": p}
    pv = "< 0.001" if p < 0.001 else "= " + format_p(p)
    if b >= 0 or p >= alpha:
        why = (
            (
                "The price coefficient is positive: people chose dearer options more.",
                "Koefisien harga positif: responden lebih memilih opsi yang lebih mahal.",
            )
            if b >= 0
            else (
                f"The price coefficient ({fmt(b, 4)}) is not clearly different from zero (p {pv}).",
                f"Koefisien harga ({fmt(b, 4)}) tidak jelas berbeda dari nol (p {pv}).",
            )
        )
        return bi_result(
            key="conjoint_cbc_price",
            how_to_read=_HTR_CONJOINT_CBC_PRICE,
            outcome="positive" if b >= 0 else "unclear",
            test=test,
            checks=checks,
            verdict=why,
            meaning=(
                "Willingness to pay divides by the price coefficient, so with a wrong sign or a coefficient near zero "
                "the money values are meaningless or hugely uncertain (Hensher et al., 2015).",
                "Kesediaan membayar dibagi dengan koefisien harga, jadi bila tandanya salah atau koefisiennya mendekati "
                "nol, nilai uangnya tidak bermakna atau sangat tidak pasti (Hensher dkk., 2015).",
            ),
            next_step=(
                "Do not report the WTP values. Check that price is coded correctly and that its range was wide "
                "enough to matter.",
                "Jangan laporkan nilai WTP. Periksa apakah harga dikodekan dengan benar dan rentangnya cukup lebar "
                "untuk berpengaruh.",
            ),
            problem=True,
            statistic=b,
            p_value=p,
            alpha=alpha,
            statistic_name="b (price)",
            details=details,
        )
    return bi_result(
        key="conjoint_cbc_price",
        how_to_read=_HTR_CONJOINT_CBC_PRICE,
        outcome="fine",
        test=test,
        checks=checks,
        verdict=(
            f"The price coefficient is negative and clear ({fmt(b, 4)}, p {pv}).",
            f"Koefisien harga negatif dan jelas ({fmt(b, 4)}, p {pv}).",
        ),
        meaning=(
            "As expected, a higher price makes an option less likely to be picked. So willingness to pay makes sense.",
            "Harga yang lebih tinggi membuat opsi lebih jarang dipilih, sesuai harapan, sehingga kesediaan membayar "
            "bermakna.",
        ),
        next_step=(
            "Report WTP with its confidence interval (fit.wtp).",
            "Laporkan WTP beserta selang kepercayaannya (fit.wtp).",
        ),
        problem=False,
        statistic=b,
        p_value=p,
        alpha=alpha,
        statistic_name="b (price)",
        details=details,
    )


def _check_holdout(fit: ChoiceConjointResult) -> BiResult | None:
    h = fit.holdout_stats
    if h is None:
        return None
    n = int(h["n_sets"])
    hits = int(round(h["hit_rate"] * n))
    p = (
        float(stats.binomtest(hits, n, h["chance_rate"], alternative="greater").pvalue)
        if n > 0
        else float("nan")
    )
    good = p < 0.05
    return bi_result(
        key="conjoint_cbc_holdout",
        outcome="good" if good else "weak",
        test=("Holdout validation", "Validasi holdout"),
        checks=(
            "Whether the model predicts choices in sets it did not see better than chance (a one-sided binomial test).",
            "Apakah model memprediksi pilihan pada set yang tidak dipakai estimasi lebih baik daripada kebetulan "
            "(uji binomial satu arah).",
        ),
        verdict=(
            f"Holdout hit rate {pct(100 * h['hit_rate'])} against {pct(100 * h['chance_rate'])} by chance "
            f"(p = {format_p(p)}).",
            f"Hit rate holdout {pct(100 * h['hit_rate'])} dibanding {pct(100 * h['chance_rate'])} secara kebetulan "
            f"(p = {format_p(p)}).",
        ),
        meaning=(
            "The model predicts new choices well."
            if good
            else "The model does not predict new choices clearly better than chance.",
            "Model memprediksi pilihan baru dengan baik."
            if good
            else "Model tidak memprediksi pilihan baru jelas lebih baik daripada kebetulan.",
        ),
        next_step=(
            "No action needed." if good else "Check the design and consider more choice tasks.",
            "Tidak perlu tindakan." if good else "Periksa desain dan pertimbangkan menambah tugas pilihan.",
        ),
        problem=not good,
        statistic=h["hit_rate"],
        p_value=p,
        statistic_name="hit rate",
        details={**h, "binomial_p": p},
    )


def _cbc_checks(fit: ChoiceConjointResult, alpha: float) -> list[BiResult]:
    c = fit.coder
    out: list[BiResult] = [_check_sample(fit), _check_fit(fit, alpha), _check_price(fit, alpha)]
    if fit.ordered:
        out.append(R.check_reversals(c, fit.ordered, fit.partworths.part_worth.to_numpy(), "conjoint_cbc"))
    assert fit._frame is not None and fit._X is not None  # noqa: S101
    out.append(
        R.check_balance(
            c, fit._frame, fit._X, "conjoint_cbc", ("alternatives shown", "alternatif yang ditampilkan")
        )
    )
    lev = R.check_levels_effect(c, fit.importance, "conjoint_cbc")
    if lev is not None:
        out.append(lev)
    out.append(
        R.check_dominance(
            fit.importance, "conjoint_cbc", who=("in the whole-sample model", "pada model seluruh sampel")
        )
    )
    hold = _check_holdout(fit)
    if hold is not None:
        out.append(hold)
    return out


# ---------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------


def choice_conjoint(
    data: pd.DataFrame,
    choice: str,
    attributes: list[str],
    *,
    choice_set: str,
    respondent: str | None = None,
    price: str | None = None,
    coding: str = "effects",
    levels: dict[str, list[Any]] | None = None,
    linear: list[str] | None = None,
    ordered: dict[str, str] | None = None,
    holdout: str | None = None,
    none: str | None = None,
    robust: bool | None = None,
    alpha: float = 0.05,
) -> ChoiceConjointResult:
    """Choice-based conjoint (CBC) analysis with McFadden's conditional logit.

    Parameters
    ----------
    data : DataFrame
        Long form: one row per alternative shown, with the attribute levels and a 0/1 (or True/False)
        column saying which alternative was chosen. Exactly one alternative per choice set is chosen.
    choice : str
        The 0/1 chosen column.
    attributes : list of str
        Attribute columns. Each distinct value is a level, unless the attribute is in ``linear``.
    choice_set : str
        Column that identifies the choice set (task). With ``respondent`` given, sets are told apart within
        each respondent, so task numbers may repeat across people.
    respondent : str, optional
        Column that identifies the person; standard errors are then clustered by person (see ``robust``).
    price : str, optional
        A numeric price column. It is entered as a number (one coefficient) and gives willingness to pay. It is
        added to ``attributes`` if not listed.
    coding : {"effects", "dummy"}, default "effects"
    levels : dict, optional
        Order of the levels of some attributes (the first is the baseline for dummy coding and for WTP).
    linear : list of str, optional
        Other numeric attributes to enter with one coefficient each (e.g. travel time).
    ordered : dict, optional
        Expected direction of some attributes, e.g. ``{"comfort": "increasing"}``; checks for reversals.
    holdout : str, optional
        A True/False column marking holdout choice sets (the same value on every row of a set).
    none : str, optional
        A True/False column marking the "none of these" (no-choice) alternative, at most one per set. Its
        attribute values are ignored (they may be empty); the model gets a ``none`` constant, the utility of
        choosing nothing compared with an average product (effects coding) or with the all-baseline product
        (dummy coding).
    robust : bool, optional
        Cluster-robust (sandwich) standard errors by respondent, as ``survival::clogit(..., cluster = id)``.
        Default: True when ``respondent`` is given.
    alpha : float, default 0.05

    Returns
    -------
    ChoiceConjointResult
    """
    alpha = check_alpha(alpha)
    check_coding(coding)
    if isinstance(attributes, str):
        attributes = [attributes]
    attributes = list(attributes)
    linear = list(linear or [])
    if price is not None:
        if price not in attributes:
            attributes.append(price)
        if price not in linear:
            linear.append(price)
    if not attributes:
        raise ValueError("Give at least one attribute column in attributes=.")
    needed = [choice, choice_set, *attributes] + [c for c in (respondent, holdout, none) if c]
    check_frame(data, needed)
    if price is not None and not pd.api.types.is_numeric_dtype(data[price]):
        raise TypeError(
            f"price={price!r} must be a numeric column (e.g. 10000, 15000). Willingness to pay needs a number. "
            "If price is text, put it in attributes= as an ordinary attribute and leave price= out."
        )
    if robust and respondent is None:
        raise ValueError("robust=True clusters standard errors by respondent; also pass respondent=.")
    robust_ = bool(respondent is not None) if robust is None else bool(robust)
    df = data.copy()
    ch = df[choice]
    if ch.isna().any() or not set(pd.unique(ch)) <= {0, 1}:
        raise ValueError(
            f"The choice column {choice!r} must hold only 1/0 (or True/False): 1 for the chosen alternative."
        )
    df["_chosen"] = ch.astype(float)
    keys = [respondent, choice_set] if respondent else [choice_set]
    df["_set"] = df.groupby(keys, sort=True).ngroup()
    per = df.groupby("_set")["_chosen"].sum()
    bad = per[per != 1]
    if len(bad):
        ex = (
            df.loc[df["_set"].isin(bad.index[:5]), keys]
            .drop_duplicates()
            .astype(str)
            .agg("/".join, axis=1)
            .tolist()
        )
        raise ValueError(
            f"{len(bad)} choice set(s) do not have exactly one chosen alternative (for example "
            f"{', '.join(ex)}). Each set needs one row with {choice} = 1."
        )
    sizes = df.groupby("_set").size()
    if (sizes < 2).any():
        raise ValueError("Every choice set needs at least two alternatives; some have only one.")
    hold_mask = np.zeros(len(df), dtype=bool)
    if holdout is not None:
        hv = df[holdout]
        if hv.isna().any() or not set(pd.unique(hv)) <= {0, 1}:
            raise ValueError(f"The holdout column {holdout!r} must hold only True/False (or 1/0).")
        if (df.groupby("_set")[holdout].nunique() > 1).any():
            raise ValueError(
                f"The holdout column {holdout!r} must have the same value on every row of a choice set."
            )
        hold_mask = hv.astype(bool).to_numpy()
        if hold_mask.all():
            raise ValueError("Every choice set is marked as holdout; some are needed for estimation.")
    none_mask = np.zeros(len(df), dtype=bool)
    if none is not None:
        nv = df[none]
        if nv.isna().any() or not set(pd.unique(nv)) <= {0, 1}:
            raise ValueError(f"The none column {none!r} must hold only True/False (or 1/0).")
        none_mask = nv.astype(bool).to_numpy()
        if (df.assign(_n=none_mask).groupby("_set")["_n"].sum() > 1).any():
            raise ValueError(f"A choice set can have at most one 'none' alternative (column {none!r}).")
        if (df.assign(_n=~none_mask).groupby("_set")["_n"].sum() < 1).any():
            raise ValueError(
                "Every choice set needs at least one real product besides the 'none' alternative."
            )
        if not none_mask.any():
            raise ValueError(
                f"The none column {none!r} marks no rows; leave none= out if there is no 'none' option."
            )
    df["_none"] = none_mask
    est = df.loc[~hold_mask].reset_index(drop=True)
    hold = df.loc[hold_mask].reset_index(drop=True)
    coder = Coder.build(est.loc[~est["_none"]], attributes, coding, levels, linear)
    ordered_ = R.check_ordered(ordered, coder)
    kp = coder.n_params
    X = _design(coder, est, none is not None)
    sets = est["_set"].rank(method="dense").astype(int).to_numpy() - 1
    chosen = est["_chosen"].to_numpy()
    clusters = None
    if robust_:
        assert respondent is not None  # noqa: S101
        clusters = est.groupby(respondent, sort=True).ngroup().to_numpy()
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            "The choice model cannot be estimated: some attribute columns are perfectly related (for example two "
            "attributes that always change together). Check the design."
        )
    lf = clogit(X, chosen, sets, clusters)
    k = X.shape[1]
    n_sets = int(sets.max()) + 1
    se = np.sqrt(np.diag(lf.cov))
    cov = lf.cov_robust if (robust_ and lf.cov_robust is not None) else lf.cov
    se_use = np.sqrt(np.diag(cov))
    z = float(stats.norm.ppf(1 - alpha / 2))
    zval = lf.coef / se_use
    names = coder.columns + (["none"] if none is not None else [])
    coefs = pd.DataFrame({"coef": lf.coef, "se": se}, index=names)
    if lf.cov_robust is not None:
        coefs["se_robust"] = np.sqrt(np.diag(lf.cov_robust))
    coefs["z"] = zval
    coefs["p"] = 2 * stats.norm.sf(np.abs(zval))
    coefs["ci_low"] = lf.coef - z * se_use
    coefs["ci_high"] = lf.coef + z * se_use
    pw = R.partworth_table(coder, lf.coef[:kp], cov[:kp, :kp], z, coding == "dummy")
    # importance: categorical ranges; linear: |b| * range of the values
    pwv = pw.part_worth.to_numpy()
    rng = []
    for a in coder.attributes:
        rows = coder.attribute_rows(a)
        rng.append(float(pwv[rows].max() - pwv[rows].min()))
    rng_arr = np.array(rng)
    imp = pd.Series(
        100 * rng_arr / rng_arr.sum() if rng_arr.sum() > 0 else np.nan,
        index=coder.attributes,
        name="importance",
    )
    imp.index.name = "attribute"
    # willingness to pay
    wtp = None
    if price is not None:
        jp = coder.attribute_cols(price)[0]
        bp = lf.coef[jp]
        rows_w = []
        for a in coder.attributes:
            if a == price:
                continue
            if a in coder.linear:
                jc = coder.attribute_cols(a)[0]
                cvec = np.zeros(k)
                cvec[jc] = 1.0
                rows_w.append((f"{a} (+1 unit)", a, "+1", cvec))
                continue
            ridx = coder.attribute_rows(a)
            ref = coder.L[ridx[0]]
            for ri in ridx[1:]:
                cvec = coder.L[ri] - ref
                rows_w.append(
                    (
                        f"{a}: {coder.level_index[ri][1]} vs {coder.level_index[ridx[0]][1]}",
                        a,
                        coder.level_index[ri][1],
                        cvec,
                    )
                )
        recs = []
        for term, a, lv, cvec0 in rows_w:
            cvec = np.zeros(k)
            cvec[: len(cvec0)] = cvec0
            num = float(cvec @ lf.coef)
            w = -num / bp
            g = -cvec / bp
            g[jp] += num / bp**2
            s = float(np.sqrt(max(g @ cov @ g, 0)))
            recs.append(
                {
                    "term": term,
                    "attribute": a,
                    "level": lv,
                    "wtp": w,
                    "se": s,
                    "ci_low": w - z * s,
                    "ci_high": w + z * s,
                }
            )
        wtp = pd.DataFrame(recs) if recs else None
    # fit statistics
    lr = 2 * (lf.loglik - lf.loglik0)
    n_alt = float(np.bincount(sets).mean())
    v = X @ lf.coef
    hit, chance = _hits(v, sets, chosen)
    fit_stats = {
        "loglik": lf.loglik,
        "loglik0": lf.loglik0,
        "lr": float(lr),
        "lr_df": float(k),
        "lr_p": float(stats.chi2.sf(lr, k)),
        "rho2": float(1 - lf.loglik / lf.loglik0),
        "adj_rho2": float(1 - (lf.loglik - k) / lf.loglik0),
        "aic": float(-2 * lf.loglik + 2 * k),
        "bic": float(-2 * lf.loglik + np.log(n_sets) * k),
        "hit_rate": hit,
        "chance_rate": chance,
        "iterations": float(lf.iterations),
        "converged": float(lf.converged),
    }
    hstats = None
    if len(hold):
        Xh = _design(coder, hold, none is not None, "holdout rows")
        hs = hold["_set"].rank(method="dense").astype(int).to_numpy() - 1
        vh = Xh @ lf.coef
        hh, hc = _hits(vh, hs, hold["_chosen"].to_numpy())
        nh = int(hs.max()) + 1
        vmax = np.full(nh, -np.inf)
        np.maximum.at(vmax, hs, vh)
        den = np.zeros(nh)
        np.add.at(den, hs, np.exp(vh - vmax[hs]))
        llh = float((hold["_chosen"].to_numpy() * (vh - vmax[hs])).sum() - np.log(den).sum())
        hstats = {"n_sets": float(nh), "hit_rate": hh, "chance_rate": hc, "loglik": llh}
    n_resp = int(est[respondent].nunique()) if respondent else 1
    tasks = float(n_sets / n_resp) if respondent else float(n_sets)
    return ChoiceConjointResult(
        choice=choice,
        attributes=attributes,
        choice_set=choice_set,
        respondent=respondent,
        price=price,
        coding=coding,
        levels=dict(coder.levels),
        linear=linear,
        n_sets=n_sets,
        n_respondents=n_resp,
        n_alternatives=n_alt,
        coefficients=coefs,
        partworths=pw,
        importance=imp,
        wtp=wtp,
        fit_stats=fit_stats,
        holdout_stats=hstats,
        robust=robust_,
        alpha=alpha,
        ordered=ordered_,
        none=none,
        _coder=coder,
        _fit=lf,
        _cov=cov,
        _frame=est.loc[~est["_none"]].reset_index(drop=True),
        _X=X[~est["_none"].to_numpy(), :kp],
        _tasks_per_resp=tasks,
    )


def _design(coder: Coder, frame: pd.DataFrame, with_none: bool, what: str = "data") -> np.ndarray:
    """Model columns of the alternatives; a 'none' alternative gets zeros and a 1 in the last column."""
    if not with_none:
        return coder.encode(frame, what)
    nm = frame["_none"].to_numpy(dtype=bool)
    X = np.zeros((len(frame), coder.n_params + 1))
    if (~nm).any():
        X[~nm, : coder.n_params] = coder.encode(frame.loc[~nm], what)
    X[:, -1] = nm.astype(float)
    return X


def _hits(v: np.ndarray, sets: np.ndarray, chosen: np.ndarray) -> tuple[float, float]:
    """Hit rate (ties shared) and the chance rate (mean of 1 / set size)."""
    n = int(sets.max()) + 1
    vmax = np.full(n, -np.inf)
    np.maximum.at(vmax, sets, v)
    top = np.isclose(v, vmax[sets], rtol=0, atol=1e-12).astype(float)
    ntop = np.zeros(n)
    np.add.at(ntop, sets, top)
    credit = np.zeros(n)
    np.add.at(credit, sets, top * chosen / ntop[sets])
    sizes = np.bincount(sets, minlength=n)
    return float(credit.mean()), float((1.0 / sizes).mean())
