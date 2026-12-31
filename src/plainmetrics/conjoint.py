"""Conjoint analysis: what people value in a product, explained in plain language.

Three entry points:

- :func:`conjoint` - rating- or ranking-based (traditional, full-profile) conjoint. Each person rates or
  ranks whole product profiles; least squares (one regression per person and one for the whole sample)
  gives the part-worth utility of every attribute level.
- :func:`choice_conjoint` - choice-based conjoint (CBC). Each person picks one product from small choice
  sets; McFadden's conditional logit gives the part-worths, with willingness to pay when price is a number.
- :func:`conjoint_design` - build the product profiles: full factorial or a D-efficient fraction.

>>> import plainmetrics as pm
>>> tea = pm.datasets.load("tea_conjoint")
>>> fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent")
>>> print(fit)  # doctest: +SKIP
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _conjoint_report as R
from ._compat import check_alpha
from ._conjoint_cbc import ChoiceConjointResult, choice_conjoint
from ._conjoint_core import Coder, OLSFit, check_coding, check_frame, d_efficiency, fedorov, importance, ols
from ._conjoint_report import FAMILY, ReportMixin, SimulationResult, fmt, pct
from ._methods_core import BiResult, MethodReport, Section, Text, bi_result, register_advice

__all__ = [
    "ConjointResult",
    "ChoiceConjointResult",
    "ConjointDesign",
    "SimulationResult",
    "choice_conjoint",
    "conjoint",
    "conjoint_design",
]

RESPONSE_TYPES = ("rating", "rank")


def _corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Pearson r, its p-value, Kendall tau-b and its p-value (NaN when undefined)."""
    if (
        len(a) < 3
        or np.ptp(a) <= 1e-9 * max(1.0, np.abs(a).max())
        or np.ptp(b) <= 1e-9 * max(1.0, np.abs(b).max())
    ):
        return (float("nan"),) * 4
    r, rp = stats.pearsonr(a, b)
    # round away floating-point noise so that equal predictions count as ties
    t, tp = stats.kendalltau(np.round(a, 9), np.round(b, 9))
    return float(r), float(rp), float(t), float(tp)


def _cluster_cov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Cluster-robust covariance (CR1, as R's sandwich::vcovCL(type = "HC1")): G/(G-1) x (n-1)/(n-k) x sandwich."""
    n, k = X.shape
    codes, _ = pd.factorize(groups)
    g = int(codes.max()) + 1
    scores = np.zeros((g, k))
    np.add.at(scores, codes, X * resid[:, None])
    bread = np.linalg.inv(X.T @ X)
    adj = g / (g - 1) * (n - 1) / (n - k)
    return adj * bread @ (scores.T @ scores) @ bread


def _hit(observed: np.ndarray, predicted: np.ndarray) -> float:
    """1 when the predicted best profile is among the observed best ones; predicted ties share the credit."""
    tol = 1e-9 * max(1.0, float(np.abs(predicted).max()))
    top_p = predicted >= predicted.max() - tol
    top_o = observed == observed.max()
    return float((top_p & top_o).sum() / top_p.sum())


@dataclass(repr=False)
class ConjointResult(ReportMixin):
    """A fitted rating- or ranking-based conjoint analysis (from :func:`conjoint`).

    Attributes
    ----------
    response, attributes, respondent, coding, response_type : as given to :func:`conjoint`.
    levels : dict
        The levels of each attribute, in the order used.
    n_obs, n_respondents : int
        Ratings used for estimation (holdout rows excluded) and number of respondents.
    constant : float
        The constant (intercept) of the whole-sample model: the predicted rating of an "average" profile
        under effects coding, or of the profile made of every first level under dummy coding.
    coefficients : DataFrame
        The whole-sample (pooled) regression: coefficient, standard error, t, p and confidence interval.
    partworths : DataFrame
        Part-worth utility of every level for the whole sample, with standard error and confidence interval.
    individual_partworths : DataFrame or None
        One row per respondent: the constant and the part-worth of every level (columns ``"attr: level"``).
        Ready for segmentation, for example ``pm.kmeans(fit.individual_partworths)``.
    importance : DataFrame
        Importance of each attribute in percent: ``average`` (worked out per respondent, then averaged, as R's
        ``conjoint::caImportance``) and ``aggregate`` (from the whole-sample part-worths).
    individual_importance : DataFrame or None
        Importance per respondent.
    fit_stats : dict
        ``r2``, ``adj_r2``, ``f``, ``f_p``, ``df_model``, ``df_resid`` (pooled model), and the profile-level
        ``pearson``, ``pearson_p``, ``kendall``, ``kendall_p`` between the mean observed rating of each profile
        and its predicted utility, plus ``mean_individual_r2``.
    respondent_fit : DataFrame or None
        Per respondent: ``n``, ``df``, ``r2``, ``adj_r2``, ``pearson``, ``kendall``, ``straight_liner`` and ``poor``.
    heterogeneity : dict or None
        F test of whether part-worths differ between respondents (pooled model with a constant per person
        against one regression per person): ``f``, ``df1``, ``df2``, ``p``.
    holdout_stats : dict or None
        Validation on the holdout rows: profile-level ``pearson`` and ``kendall``, mean per-respondent
        ``pearson`` and ``kendall``, and ``hit_rate`` (share of respondents whose top-rated holdout was
        predicted top).
    ideal_profile, worst_profile : dict
        The best and worst level of every attribute (whole sample).
    ideal_utility, worst_utility : float
        Total utility of those profiles.
    poor_fit : list
        Respondents flagged by the fit check (straight-liners or adjusted R2 of 0 or less).
    """

    response: str
    attributes: list[str]
    respondent: str | None
    coding: str
    response_type: str
    levels: dict[str, list[Any]]
    n_obs: int
    n_respondents: int
    constant: float
    coefficients: pd.DataFrame
    partworths: pd.DataFrame
    individual_partworths: pd.DataFrame | None
    importance: pd.DataFrame
    individual_importance: pd.DataFrame | None
    fit_stats: dict[str, float]
    respondent_fit: pd.DataFrame | None
    heterogeneity: dict[str, float] | None
    holdout_stats: dict[str, float] | None
    ideal_profile: dict[str, Any]
    worst_profile: dict[str, Any]
    ideal_utility: float
    worst_utility: float
    poor_fit: list[Any]
    alpha: float
    ordered: dict[str, str] = field(default_factory=dict)
    holdout: str | None = None
    robust: bool = False
    _coder: Coder | None = None
    _pooled: OLSFit | None = None
    _data: pd.DataFrame | None = None
    _ind_params: np.ndarray | None = None
    _ind_ids: list[Any] = field(default_factory=list)
    _n_per_resp: float = 0.0
    _X: np.ndarray | None = None

    def __repr__(self) -> str:
        return (
            f"<ConjointResult: {self.n_respondents} respondent(s), {len(self.attributes)} attributes, "
            f"{self.coding} coding>"
        )

    # -- accessors -------------------------------------------------------------------------------
    @property
    def coder(self) -> Coder:
        assert self._coder is not None  # noqa: S101 - set by conjoint()
        return self._coder

    @property
    def n_parameters(self) -> int:
        """Number of values estimated per respondent: the constant plus one per level, less one per attribute."""
        return self.coder.n_params + 1

    def partworths_of(self, attribute: str) -> pd.DataFrame:
        """The part-worth rows of one attribute."""
        if attribute not in self.attributes:
            raise KeyError(f"No attribute {attribute!r}. Attributes: {', '.join(self.attributes)}.")
        return self.partworths[self.partworths.attribute == attribute].reset_index(drop=True)

    def utility(self, profiles: Any, individual: bool = False) -> pd.Series | pd.DataFrame:
        """Total utility (predicted rating) of any profiles.

        ``profiles`` is a DataFrame, a list of dicts, a dict of name -> dict, or one dict. With
        ``individual=True`` the result has one row per respondent and one column per profile.
        """
        if isinstance(profiles, dict) and all(a in profiles for a in self.attributes):
            profiles = [profiles]
        frame = R.product_frame(profiles, self.attributes)
        Z = np.column_stack([np.ones(len(frame)), self.coder.encode(frame, "profiles")])
        if individual:
            if self._ind_params is None:
                raise ValueError("Individual utilities need respondent= and enough profiles per respondent.")
            return pd.DataFrame(self._ind_params @ Z.T, index=self._ind_ids, columns=frame.index)
        assert self._pooled is not None  # noqa: S101
        return pd.Series(Z @ self._pooled.coef, index=frame.index, name="utility")

    def simulate(
        self,
        products: Any,
        rules: str | list[str] | tuple[str, ...] = R.RULES,
        scale: float = 1.0,
        exclude_negative_logit: bool = False,
    ) -> SimulationResult:
        """Market simulator: predicted share of each product.

        Parameters
        ----------
        products : DataFrame, list of dicts or dict of name -> dict
            The products to compare, each with a level for every attribute.
        rules : str or list, default all three
            ``"first_choice"`` (each person picks their best product), ``"btl"`` (share of preference:
            utility / sum of utilities) and ``"logit"`` (exp(scale x utility) / sum).
        scale : float, default 1
            Multiplier of the utilities in the logit rule (larger = closer to first choice).
        exclude_negative_logit : bool, default False
            Leave out respondents with a negative utility from the logit rule too, as R's ``conjoint::caLogit``
            does.

        Shares average each respondent's own prediction when ``respondent=`` was given; otherwise they come
        from the whole-sample utilities.
        """
        rules_ = R.check_rules(rules, R.RULES)
        if not scale > 0:
            raise ValueError(f"scale must be a positive number; got {scale!r}.")
        frame = R.product_frame(products, self.attributes)
        Z = np.column_stack([np.ones(len(frame)), self.coder.encode(frame, "products")])
        if self._ind_params is not None:
            U = self._ind_params @ Z.T
            individual = True
        else:
            assert self._pooled is not None  # noqa: S101
            U = (Z @ self._pooled.coef).reshape(1, -1)
            individual = False
        out = pd.DataFrame(index=frame.index)
        out["utility"] = U.mean(axis=0)
        used: dict[str, int] = {}
        for rule in rules_:
            if rule == "first_choice":
                out[rule] = R.first_choice_shares(U)
                used[rule] = U.shape[0]
            elif rule == "btl":
                out[rule], used[rule] = R.btl_shares(U)
            else:
                out[rule], used[rule] = R.logit_shares(U, scale, exclude_negative_logit)
        notes: list[Text] = []
        if "btl" in used and used["btl"] < U.shape[0]:
            notes.append(
                (
                    f"BTL left out {U.shape[0] - used['btl']} respondent(s) with a negative utility for some product.",
                    f"BTL mengeluarkan {U.shape[0] - used['btl']} responden yang punya utilitas negatif untuk suatu "
                    "produk.",
                )
            )
        if not individual:
            notes.append(
                (
                    "These shares come from the whole-sample utilities, so first choice gives everything to one "
                    "product. Pass respondent= to conjoint() for shares that average each person's choice.",
                    "Pangsa ini berasal dari utilitas seluruh sampel, sehingga pilihan pertama memberi semuanya ke satu "
                    "produk. Isi respondent= pada conjoint() agar pangsa merata-ratakan pilihan tiap orang.",
                )
            )
        return SimulationResult(
            products=frame,
            shares=out,
            rules=rules_,
            n_respondents=U.shape[0],
            n_used=used,
            scale=scale,
            individual=individual,
            kind="rating",
            alpha=self.alpha,
            notes=notes,
        )

    def without_poor_fit(self) -> ConjointResult:
        """The same analysis without the respondents flagged by the fit check (for a sensitivity check)."""
        if not self.poor_fit:
            return self
        assert self._data is not None and self.respondent is not None  # noqa: S101
        keep = self._data[~self._data[self.respondent].isin(self.poor_fit)]
        return conjoint(
            keep,
            self.response,
            self.attributes,
            respondent=self.respondent,
            coding=self.coding,
            levels=self.levels,
            ordered=self.ordered or None,
            holdout=self.holdout,
            response_type="rating",
            robust=self.robust,
            alpha=self.alpha,
        )

    def plot(self, kind: str = "partworths", ax: Any = None) -> Any:
        """Standard plots: ``"partworths"`` (bar chart per attribute), ``"importance"`` or ``"fit"``
        (histogram of each respondent's R2). Returns the matplotlib Figure (partworths) or Axes."""
        from ._conjoint_plots import plot_fit_hist, plot_importance, plot_partworths

        if kind == "partworths":
            return plot_partworths(self.partworths, self.attributes)
        if kind == "importance":
            return plot_importance(self.importance, ax=ax)
        if kind == "fit":
            if self.respondent_fit is None:
                raise ValueError("The fit plot needs respondent= (one regression per person).")
            return plot_fit_hist(self.respondent_fit, ax=ax)
        raise ValueError(f"kind must be 'partworths', 'importance' or 'fit'; got {kind!r}.")

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph for a thesis, in English or Bahasa Indonesia."""
        from ._methods_core import pick

        imp = self.importance["average" if self.individual_importance is not None else "aggregate"]
        order = imp.sort_values(ascending=False)
        ranking = ", ".join(f"{a} ({pct(v)})" for a, v in order.items())
        ideal = ", ".join(f"{a} {v}" for a, v in self.ideal_profile.items())
        n_prof = int(self.fit_stats["n_profiles"])
        if self.respondent:
            resp = f"{self.n_respondents} respondents rated {self._n_per_resp:g} product profiles"
            resp_id = f"{self.n_respondents} responden menilai {self._n_per_resp:g} profil produk"
        else:
            resp = f"There were {self.n_obs} ratings of {n_prof} product profiles"
            resp_id = f"Terdapat {self.n_obs} penilaian atas {n_prof} profil produk"
        coding_en = "effects (sum-to-zero) coding" if self.coding == "effects" else "dummy coding"
        coding_id = "effects coding (jumlah nol)" if self.coding == "effects" else "dummy coding"
        en = (
            f"A rating-based conjoint analysis was carried out. {resp} "
            f"described by {len(self.attributes)} attributes ({', '.join(self.attributes)}). Part-worth utilities "
            f"were estimated by ordinary least squares with {coding_en}"
            + (", for each respondent and for the whole sample" if self.respondent else "")
            + ". Attribute importance was computed as each attribute's share of the summed part-worth ranges"
            + (", per respondent and then averaged" if self.individual_importance is not None else "")
            + f": {ranking}. The most preferred profile was {ideal}. The whole-sample model had "
            f"R2 = {fmt(self.fit_stats['r2'], 3)}; the mean observed rating of each profile correlated with its "
            f"predicted utility at Pearson r = {fmt(self.fit_stats['pearson'], 3)} and Kendall tau = "
            f"{fmt(self.fit_stats['kendall'], 3)}."
        )
        id_ = (
            f"Analisis konjoin berbasis rating dilakukan. {resp_id} yang "
            f"dijelaskan oleh {len(self.attributes)} atribut ({', '.join(self.attributes)}). Utilitas part-worth "
            f"diestimasi dengan metode kuadrat terkecil biasa (OLS) menggunakan {coding_id}"
            + (", untuk setiap responden dan untuk seluruh sampel" if self.respondent else "")
            + ". Kepentingan atribut dihitung sebagai bagian rentang part-worth tiap atribut terhadap jumlah "
            "seluruh rentang"
            + (", per responden lalu dirata-ratakan" if self.individual_importance is not None else "")
            + f": {ranking}. Profil yang paling disukai adalah {ideal}. Model seluruh sampel memiliki "
            f"R2 = {fmt(self.fit_stats['r2'], 3)}; rata-rata rating tiap profil berkorelasi dengan utilitas "
            f"prediksinya sebesar Pearson r = {fmt(self.fit_stats['pearson'], 3)} dan Kendall tau = "
            f"{fmt(self.fit_stats['kendall'], 3)}."
        )
        return pick((en, id_), language)

    # -- the reading -----------------------------------------------------------------------------
    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        alpha = check_alpha(alpha)
        sections = _rating_sections(self)
        results = _rating_checks(self, alpha) if checks else []
        tables = {
            "partworths": self.partworths,
            "coefficients": self.coefficients,
            "importance": self.importance,
        }
        if self.individual_partworths is not None:
            tables["individual_partworths"] = self.individual_partworths
        if self.individual_importance is not None:
            tables["individual_importance"] = self.individual_importance
        if self.respondent_fit is not None:
            tables["respondent_fit"] = self.respondent_fit
        return MethodReport(
            title="Checks for the conjoint analysis",
            title_id="Pemeriksaan analisis konjoin",
            results=list(results),
            notes=[],
            method=(
                "Conjoint analysis (rating-based, full profile)",
                "Analisis konjoin (berbasis rating, profil penuh)",
            ),
            about=(
                "Conjoint analysis finds out what people value in a product. People rate whole products "
                "(profiles) made of attributes such as price or flavour, each at some level. A regression then "
                "splits each rating into part-worths: how much each level adds to or takes away from liking "
                "(Green & Srinivasan, 1978).",
                "Analisis konjoin mengungkap apa yang dihargai orang dari sebuah produk. Responden menilai produk "
                "utuh (profil) yang tersusun dari atribut seperti harga atau rasa, masing-masing pada level tertentu. "
                "Regresi lalu memecah setiap nilai menjadi part-worth: seberapa besar tiap level menambah atau "
                "mengurangi kesukaan (Green & Srinivasan, 1978).",
            ),
            sections=sections,
            tables=tables,
            fitted=self,
        )


# ---------------------------------------------------------------------------------------------------
# Reading of a rating-based conjoint
# ---------------------------------------------------------------------------------------------------


def _coding_line(coding: str) -> Text:
    if coding == "effects":
        return (
            "Effects coding is used: the part-worths of each attribute add up to zero, so a positive value means "
            "the level is liked more than the average level of that attribute, and a negative value less.",
            "Pengodean yang dipakai adalah effects coding: part-worth tiap atribut berjumlah nol, sehingga nilai positif berarti level itu "
            "lebih disukai daripada rata-rata level atribut tersebut, dan nilai negatif berarti kurang disukai.",
        )
    return (
        "Dummy coding is used: the first level of each attribute is the baseline (part-worth 0), and every other "
        "part-worth says how much more (or less) that level is liked than the baseline.",
        "Pengodean yang dipakai adalah dummy coding: level pertama tiap atribut menjadi pembanding (part-worth 0), dan part-worth lainnya "
        "menunjukkan seberapa lebih (atau kurang) disukai level itu dibanding pembandingnya.",
    )


def _rating_sections(fit: ConjointResult) -> list[Section]:
    c = fit.coder
    lv_text = "; ".join(f"{a}: {', '.join(str(v) for v in c.levels[a])}" for a in fit.attributes)
    who_en = (
        f"{fit.n_respondents} respondents" if fit.respondent else "the sample (no respondent column given)"
    )
    who_id = f"{fit.n_respondents} responden" if fit.respondent else "sampel (tanpa kolom responden)"
    rank_en = (
        " The answers were ranks, turned into scores so that a higher number means more liked (score = number of "
        "profiles + 1 - rank)."
        if fit.response_type == "rank"
        else ""
    )
    rank_id = (
        " Jawabannya berupa peringkat, diubah menjadi skor sehingga angka lebih tinggi berarti lebih disukai "
        "(skor = jumlah profil + 1 - peringkat)."
        if fit.response_type == "rank"
        else ""
    )
    n_prof = int(fit.fit_stats["n_profiles"])
    if fit.respondent:
        first: Text = (
            f"{fit.n_obs} ratings from {who_en}, about {fit._n_per_resp:g} profiles each.{rank_en}",
            f"{fit.n_obs} penilaian dari {who_id}, sekitar {fit._n_per_resp:g} profil per orang.{rank_id}",
        )
    else:
        first = (
            f"{fit.n_obs} ratings of {n_prof} distinct profiles from {who_en}.{rank_en}",
            f"{fit.n_obs} penilaian atas {n_prof} profil berbeda dari {who_id}.{rank_id}",
        )
    data_lines: list[Text | Any] = [
        first,
        (f"Attributes and levels: {lv_text}.", f"Atribut dan level: {lv_text}."),
        _coding_line(fit.coding),
        (
            f"{'Each person' + chr(39) + 's model' if fit.respondent else 'The model'} estimates {fit.n_parameters} "
            "values: a constant plus one part-worth per level, less one per attribute (the last one follows from "
            "the others).",
            f"{'Model tiap orang' if fit.respondent else 'Model'} mengestimasi {fit.n_parameters} nilai: satu "
            "konstanta ditambah satu part-worth per level, dikurangi satu per atribut (yang terakhir mengikuti dari "
            "yang lain).",
        ),
    ]
    if fit.holdout_stats is not None:
        data_lines.append(
            (
                f"{int(fit.holdout_stats['n_rows'])} holdout ratings were kept out of the estimation and used only "
                "to test the predictions.",
                f"{int(fit.holdout_stats['n_rows'])} penilaian holdout tidak dipakai dalam estimasi, hanya untuk "
                "menguji prediksi.",
            )
        )
    secs = [Section(title=("What was analysed", "Apa yang dianalisis"), lines=data_lines)]
    pw = fit.partworths
    pw_lines = R.partworth_lines(pw, fit.attributes)
    pw_lines.append(
        (
            f"The constant is {fmt(fit.constant)}: "
            + (
                "the predicted rating of a profile with average levels."
                if fit.coding == "effects"
                else "the predicted rating of the profile made of every first level."
            ),
            f"Konstantanya {fmt(fit.constant)}: "
            + (
                "perkiraan nilai untuk profil dengan level rata-rata."
                if fit.coding == "effects"
                else "perkiraan nilai untuk profil yang tersusun dari semua level pertama."
            ),
        )
    )
    ci = int(round((1 - fit.alpha) * 100))
    if fit.robust:
        pw_lines.append(
            (
                f"The standard errors and {ci}% confidence intervals are cluster-robust: they allow for the fact "
                f"that the same person gave many ratings (clustered by {fit.respondent}).",
                f"Galat baku dan selang kepercayaan {ci}% bersifat cluster-robust: memperhitungkan bahwa orang yang "
                f"sama memberi banyak penilaian (dikelompokkan menurut {fit.respondent}).",
            )
        )
    else:
        robust_en = (
            " Cluster-robust standard errors, which allow for this, are in fit.coefficients['se_robust'] (use "
            "robust=True to base the intervals on them)."
            if "se_robust" in fit.coefficients
            else ""
        )
        robust_id = (
            " Galat baku cluster-robust, yang memperhitungkan hal ini, ada di fit.coefficients['se_robust'] "
            "(gunakan robust=True agar selang memakainya)."
            if "se_robust" in fit.coefficients
            else ""
        )
        pw_lines.append(
            (
                f"The standard errors and {ci}% confidence intervals come from the pooled regression of all "
                "ratings. They treat every rating as independent, so they are a bit too narrow when the same person "
                "gives many ratings." + robust_en,
                f"Galat baku dan selang kepercayaan {ci}% berasal dari regresi gabungan semua penilaian. Perhitungan "
                "ini menganggap setiap penilaian independen, sehingga sedikit terlalu sempit bila orang yang sama "
                "memberi banyak penilaian." + robust_id,
            )
        )
    secs.append(
        Section(
            title=(
                "Part-worths: how much each level adds (whole sample)",
                "Part-worth: sumbangan tiap level (seluruh sampel)",
            ),
            lines=pw_lines,
            table=pw.set_index(["attribute", "level"]),
            table_id_columns=R.PW_ID,
        )
    )
    imp = fit.importance
    use = "average" if "average" in imp and imp["average"].notna().any() else "aggregate"
    order = imp[use].sort_values(ascending=False)
    imp_lines: list[Text | Any] = [
        (
            "Importance is the range of an attribute's part-worths (best minus worst level) as a share of the sum "
            "of all ranges. It says how much an attribute can change liking, given the levels tested.",
            "Kepentingan (importance) adalah rentang part-worth suatu atribut (level terbaik dikurangi terburuk) "
            "sebagai bagian dari jumlah semua rentang. Angka ini menunjukkan seberapa besar suatu atribut dapat "
            "mengubah kesukaan, untuk level yang diuji.",
        ),
        (
            f"Ranking: {', '.join(f'{a} {pct(v)}' for a, v in order.items())}.",
            f"Urutan: {', '.join(f'{a} {pct(v)}' for a, v in order.items())}.",
        ),
    ]
    if use == "average":
        imp_lines.append(
            (
                "'average' works out importance for each person and then averages it (as R's conjoint package "
                "does); 'aggregate' uses the whole-sample part-worths. They differ when people like opposite levels: "
                "opposite tastes cancel out in the aggregate but not in the average. Report the average.",
                "Kolom 'rata-rata per orang' (average) menghitung kepentingan untuk tiap orang lalu merata-ratakannya "
                "(seperti paket R conjoint); kolom 'agregat' (aggregate) memakai part-worth seluruh sampel. Keduanya "
                "berbeda bila orang menyukai level yang berlawanan: selera yang berlawanan saling meniadakan pada "
                "agregat, tetapi tidak pada rata-rata per orang. Laporkan rata-rata per orang.",
            )
        )
    secs.append(
        Section(
            title=("Attribute importance (%)", "Kepentingan atribut (%)"),
            lines=imp_lines,
            table=imp,
            table_id_columns={"average": "rata-rata per orang", "aggregate": "agregat"},
            digits=2,
        )
    )
    ideal = ", ".join(f"{a} {v}" for a, v in fit.ideal_profile.items())
    worst = ", ".join(f"{a} {v}" for a, v in fit.worst_profile.items())
    secs.append(
        Section(
            title=("Best and worst profile", "Profil terbaik dan terburuk"),
            lines=[
                (
                    f"The most liked combination is {ideal}, with a predicted rating of {fmt(fit.ideal_utility)}.",
                    f"Kombinasi yang paling disukai adalah {ideal}, dengan perkiraan nilai {fmt(fit.ideal_utility)}.",
                ),
                (
                    f"The least liked is {worst}, with {fmt(fit.worst_utility)}. Use fit.utility(...) for the "
                    "predicted rating of any profile and fit.simulate(...) to compare products.",
                    f"Yang paling tidak disukai adalah {worst}, dengan {fmt(fit.worst_utility)}. Gunakan "
                    "fit.utility(...) untuk perkiraan nilai profil apa pun dan fit.simulate(...) untuk membandingkan "
                    "produk.",
                ),
            ],
        )
    )
    fs = fit.fit_stats
    fit_lines: list[Text | Any] = [
        (
            f"Profile level: the mean rating of each profile and its predicted utility agree with Pearson r = "
            f"{fmt(fs['pearson'], 3)} and Kendall tau = {fmt(fs['kendall'], 3)} (1 = perfect agreement). Kendall's "
            "tau only looks at the order of the profiles.",
            f"Tingkat profil: rata-rata nilai tiap profil dan utilitas prediksinya sejalan dengan Pearson r = "
            f"{fmt(fs['pearson'], 3)} dan Kendall tau = {fmt(fs['kendall'], 3)} (1 = sejalan sempurna). Kendall tau "
            "hanya melihat urutan profil.",
        ),
        (
            f"Pooled model of all ratings: R2 = {fmt(fs['r2'], 3)}, adjusted R2 = {fmt(fs['adj_r2'], 3)} "
            f"(F = {fmt(fs['f'])}, p {('< 0.001' if fs['f_p'] < 0.001 else '= ' + format(fs['f_p'], '.3f'))}). R2 is "
            "the share of the differences in ratings that the attributes explain.",
            f"Model gabungan semua penilaian: R2 = {fmt(fs['r2'], 3)}, R2 disesuaikan = {fmt(fs['adj_r2'], 3)} "
            f"(F = {fmt(fs['f'])}, p {('< 0.001' if fs['f_p'] < 0.001 else '= ' + format(fs['f_p'], '.3f'))}). "
            "R2 adalah bagian perbedaan nilai yang dijelaskan oleh atribut.",
        ),
    ]
    if fit.respondent_fit is not None:
        mr2 = fs["mean_individual_r2"]
        fit_lines.append(
            (
                f"One model per person: mean R2 = {fmt(mr2, 3)}. It is usually much higher than the pooled R2, "
                "because each person has their own taste and the pooled model forces one taste on everyone.",
                f"Satu model per orang: rata-rata R2 = {fmt(mr2, 3)}. Nilainya biasanya jauh lebih tinggi daripada R2 "
                "gabungan, karena setiap orang punya selera sendiri, sedangkan model gabungan memaksakan satu selera "
                "untuk semua.",
            )
        )
    secs.append(Section(title=("How well the model fits", "Seberapa cocok modelnya"), lines=fit_lines))
    if fit.holdout_stats is not None:
        h = fit.holdout_stats
        hl: list[Text | Any] = [
            (
                f"Profile level on the holdouts: Pearson r = {fmt(h['pearson'], 3)}, Kendall tau = "
                f"{fmt(h['kendall'], 3)}.",
                f"Tingkat profil pada holdout: Pearson r = {fmt(h['pearson'], 3)}, Kendall tau = {fmt(h['kendall'], 3)}.",
            )
        ]
        if np.isfinite(h.get("mean_pearson", np.nan)):
            hl.append(
                (
                    f"Per person: mean Pearson r = {fmt(h['mean_pearson'], 3)}, mean Kendall tau = "
                    f"{fmt(h['mean_kendall'], 3)}; the top-rated holdout was predicted top for "
                    f"{pct(100 * h['hit_rate'])} of respondents.",
                    f"Per orang: rata-rata Pearson r = {fmt(h['mean_pearson'], 3)}, rata-rata Kendall tau = "
                    f"{fmt(h['mean_kendall'], 3)}; holdout dengan nilai tertinggi diprediksi tertinggi untuk "
                    f"{pct(100 * h['hit_rate'])} responden.",
                )
            )
        secs.append(Section(title=("Holdout validation", "Validasi holdout"), lines=hl))
    return secs


_HTR_CONJOINT_HETEROGENEITY: Text = (
    "A small p-value (below alpha) means one set of part-worths does not fit everyone: people want different things.",
    "Nilai p yang kecil (di bawah alpha) berarti satu set part-worth tidak cocok untuk semua orang: keinginan orang "
    "berbeda-beda.",
)

_HTR_CONJOINT_DF: Text = (
    "Degrees of freedom are profiles left over after estimating each value. More is better; 0 means a perfect but "
    "meaningless fit.",
    "Derajat bebas adalah sisa profil setelah setiap nilai diestimasi. Makin banyak makin baik; 0 berarti cocok "
    "sempurna tetapi tidak bermakna.",
)

_HTR_CONJOINT_FIT: Text = (
    "Adjusted R2 is the share of a person's rating differences the attributes explain, with a penalty for the "
    "number of values. 0 or less means no better than chance.",
    "R2 disesuaikan adalah bagian perbedaan nilai seseorang yang dijelaskan atribut, dengan penalti untuk jumlah "
    "nilai. 0 atau kurang berarti tidak lebih baik daripada kebetulan.",
)

_HTR_CONJOINT_HOLDOUT: Text = (
    "Kendall's tau runs from -1 to 1; above 0 with a small p-value means the model ranks unseen profiles in the "
    "right order.",
    "Kendall tau bernilai -1 sampai 1; di atas 0 dengan nilai p kecil berarti model mengurutkan profil yang tidak "
    "dipakai estimasi dengan benar.",
)


# ---------------------------------------------------------------------------------------------------
# Checks of a rating-based conjoint
# ---------------------------------------------------------------------------------------------------


def _check_df(fit: ConjointResult) -> BiResult:
    p = fit.n_parameters
    n = fit._n_per_resp
    df = n - p
    ratio = n / p
    test = ("Enough profiles per respondent", "Cukup profil per responden")
    checks = (
        "Whether each person rated enough profiles for the values the model has to find.",
        "Apakah setiap orang menilai cukup profil untuk jumlah nilai yang diestimasi model.",
    )
    details = {"profiles": n, "parameters": p, "df": df, "ratio": ratio}
    if fit.respondent is None:
        n_prof = fit.fit_stats["n_profiles"]
        enough = n_prof >= 1.5 * p
        return bi_result(
            key="conjoint_df",
            how_to_read=_HTR_CONJOINT_DF,
            outcome="pooled_enough" if enough else "pooled_tight",
            test=test,
            checks=checks,
            verdict=(
                f"The data hold {n_prof:g} distinct profiles for {p} values ({fmt(n_prof / p)} times as many). Without "
                "a respondent column, every rating is pooled into one model.",
                f"Data berisi {n_prof:g} profil berbeda untuk {p} nilai ({fmt(n_prof / p)} kali lipat). Tanpa kolom "
                "responden, semua penilaian digabung dalam satu model.",
            ),
            meaning=(
                "The whole-sample part-worths can be estimated, but differences between people cannot be seen."
                if enough
                else "There are fewer distinct profiles than the common 1.5-times rule asks for (Orme, 2010), so the "
                "part-worths rest on few profiles.",
                "Part-worth seluruh sampel dapat diestimasi, tetapi perbedaan antarorang tidak terlihat."
                if enough
                else "Profil berbeda lebih sedikit daripada aturan umum 1,5 kali (Orme, 2010), sehingga part-worth "
                "bertumpu pada sedikit profil.",
            ),
            next_step=(
                "Pass respondent= to see each person's part-worths and the checks of fit and differences.",
                "Isi respondent= untuk melihat part-worth tiap orang serta pemeriksaan kecocokan dan perbedaan.",
            ),
            problem=not enough,
            statistic=n_prof - p,
            statistic_name="df",
            details={**details, "profiles": n_prof, "df": n_prof - p, "ratio": n_prof / p},
        )
    if df < 0 or (fit.respondent is not None and fit._ind_params is None):
        return bi_result(
            key="conjoint_df",
            how_to_read=_HTR_CONJOINT_DF,
            outcome="too_few",
            test=test,
            checks=checks,
            verdict=(
                f"Each person rated {n:g} profiles, but the model needs at least {p} to estimate {p} values, so "
                "part-worths for each person cannot be worked out.",
                f"Setiap orang menilai {n:g} profil, padahal model memerlukan sedikitnya {p} untuk mengestimasi {p} "
                "nilai, jadi part-worth per orang tidak dapat dihitung.",
            ),
            meaning=(
                "Only the whole-sample results are available. They hide differences between people.",
                "Hanya hasil seluruh sampel yang tersedia. Hasil ini menyembunyikan perbedaan antarorang.",
            ),
            next_step=(
                "Use more profiles per person, fewer attributes or fewer levels, or switch to choice-based "
                "conjoint (pm.choice_conjoint), which pools choices across people.",
                "Gunakan lebih banyak profil per orang, kurangi atribut atau level, atau beralih ke konjoin berbasis "
                "pilihan (pm.choice_conjoint), yang menggabungkan pilihan antarorang.",
            ),
            problem=True,
            statistic=df,
            statistic_name="df",
            details=details,
        )
    if ratio < 1.5:
        return bi_result(
            key="conjoint_df",
            how_to_read=_HTR_CONJOINT_DF,
            outcome="tight",
            test=test,
            checks=checks,
            verdict=(
                f"Each person rated {n:g} profiles for {p} values, only {fmt(ratio)} times as many (leaving {df:g} "
                "degrees of freedom).",
                f"Setiap orang menilai {n:g} profil untuk {p} nilai, hanya {fmt(ratio)} kali lipat (tersisa {df:g} "
                "derajat bebas).",
            ),
            meaning=(
                "A common rule in conjoint practice is at least 1.5 times as many profiles as values to estimate "
                "(Orme, 2010). With fewer, each person's part-worths follow their random slips closely, and their "
                "fit looks better than it is (with 0 degrees of freedom R2 is always 1).",
                "Aturan umum dalam praktik konjoin adalah sedikitnya 1,5 kali lebih banyak profil daripada nilai yang "
                "diestimasi (Orme, 2010). Bila kurang, part-worth tiap orang sangat mengikuti kekeliruan acaknya, dan "
                "kecocokannya tampak lebih baik daripada kenyataannya (dengan 0 derajat bebas, R2 selalu 1).",
            ),
            next_step=(
                "Read individual results with care and rely more on the whole-sample results. In a new study, "
                "add profiles or drop a level.",
                "Baca hasil per orang dengan hati-hati dan lebih andalkan hasil seluruh sampel. Pada penelitian "
                "berikutnya, tambah profil atau kurangi level.",
            ),
            problem=True,
            statistic=df,
            statistic_name="df",
            details=details,
        )
    return bi_result(
        key="conjoint_df",
        how_to_read=_HTR_CONJOINT_DF,
        outcome="enough",
        test=test,
        checks=checks,
        verdict=(
            f"Each person rated {n:g} profiles for {p} values, {fmt(ratio)} times as many ({df:g} degrees of freedom "
            "left).",
            f"Setiap orang menilai {n:g} profil untuk {p} nilai, {fmt(ratio)} kali lipat (tersisa {df:g} derajat "
            "bebas).",
        ),
        meaning=(
            "That meets the common rule of at least 1.5 times as many profiles as values (Orme, 2010). So each "
            "person's part-worths can be found.",
            "Ini memenuhi aturan umum sedikitnya 1,5 kali lebih banyak profil daripada nilai (Orme, 2010), sehingga "
            "part-worth tiap orang dapat diestimasi.",
        ),
        next_step=("No action needed.", "Tidak perlu tindakan."),
        problem=False,
        statistic=df,
        statistic_name="df",
        details=details,
    )


def _check_fit(fit: ConjointResult, share_limit: float = 20.0) -> BiResult | None:
    rf = fit.respondent_fit
    if rf is None:
        return None
    n = len(rf)
    flat = rf.index[rf.straight_liner].tolist()
    poor = rf.index[rf.poor].tolist()
    share = 100.0 * len(poor) / max(1, n)
    test = ("Respondents with poor fit", "Responden dengan kecocokan rendah")
    checks = (
        "Whether some people's ratings do not follow the attributes at all (careless or random answers).",
        "Apakah penilaian sebagian orang sama sekali tidak mengikuti atribut (jawaban asal-asalan atau acak).",
    )
    details = {"poor": poor, "straight_liners": flat, "share": share, "n": n}
    if fit._n_per_resp - fit.n_parameters <= 0:
        return bi_result(
            key="conjoint_fit",
            how_to_read=_HTR_CONJOINT_FIT,
            outcome="no_df",
            test=test,
            checks=checks,
            verdict=(
                "Each person's fit cannot be judged: with no degrees of freedom left, every model fits perfectly.",
                "Kecocokan tiap orang tidak bisa dinilai: tanpa derajat bebas tersisa, setiap model cocok sempurna.",
            ),
            meaning=(
                "R2 = 1 here says nothing about how consistent people were.",
                "R2 = 1 di sini tidak mengatakan apa pun tentang konsistensi responden.",
            ),
            next_step=(
                "Add holdout profiles (holdout=) to test the predictions.",
                "Tambahkan profil holdout (holdout=) untuk menguji prediksi.",
            ),
            problem=None,
            details=details,
        )
    if share > share_limit or flat:
        flat_en = f" {len(flat)} gave the same rating to every profile (straight-lining)." if flat else ""
        flat_id = (
            f" {len(flat)} orang memberi nilai yang sama untuk semua profil (straight-lining)."
            if flat
            else ""
        )
        return bi_result(
            key="conjoint_fit",
            how_to_read=_HTR_CONJOINT_FIT,
            outcome="poor",
            test=test,
            checks=checks,
            verdict=(
                f"{len(poor)} of {n} respondents ({pct(share)}) have an adjusted R2 of 0 or less: the attributes "
                f"explain their ratings no better than chance.{flat_en}",
                f"{len(poor)} dari {n} responden ({pct(share)}) memiliki R2 disesuaikan 0 atau kurang: atribut tidak "
                f"menjelaskan penilaian mereka lebih baik daripada kebetulan.{flat_id}",
            ),
            meaning=(
                "These people may have answered carelessly, misunderstood the task, or used a rule the model does "
                f"not capture. plainmetrics flags this when more than {share_limit:g}% of respondents fit poorly or "
                "anyone straight-lines.",
                "Orang-orang ini mungkin menjawab asal-asalan, salah memahami tugas, atau memakai aturan yang tidak "
                f"tertangkap model. plainmetrics menandai hal ini bila lebih dari {share_limit:g}% responden kurang "
                "cocok atau ada yang straight-lining.",
            ),
            next_step=(
                "Compare the results with and without them: fit.without_poor_fit(). Report both if they differ; "
                "do not drop people only to get nicer numbers.",
                "Bandingkan hasil dengan dan tanpa mereka: fit.without_poor_fit(). Laporkan keduanya bila berbeda; "
                "jangan membuang responden hanya demi angka yang lebih bagus.",
            ),
            problem=True,
            statistic=share,
            statistic_name="% (adj. R2 <= 0)",
            details=details,
        )
    return bi_result(
        key="conjoint_fit",
        how_to_read=_HTR_CONJOINT_FIT,
        outcome="fine",
        test=test,
        checks=checks,
        verdict=(
            f"{len(poor)} of {n} respondents ({pct(share)}) fit poorly (adjusted R2 of 0 or less), and nobody gave "
            "the same rating to every profile.",
            f"{len(poor)} dari {n} responden ({pct(share)}) kurang cocok (R2 disesuaikan 0 atau kurang), dan tidak "
            "ada yang memberi nilai sama untuk semua profil.",
        ),
        meaning=(
            f"That is within plainmetrics' limit of {share_limit:g}%. Most people's ratings follow the attributes.",
            f"Ini masih dalam batas plainmetrics sebesar {share_limit:g}%. Penilaian kebanyakan orang mengikuti atribut.",
        ),
        next_step=(
            "No action needed. fit.poor_fit lists anyone flagged." if poor else "No action needed.",
            "Tidak perlu tindakan. fit.poor_fit berisi responden yang ditandai."
            if poor
            else "Tidak perlu tindakan.",
        ),
        problem=False,
        statistic=share,
        statistic_name="% (adj. R2 <= 0)",
        details=details,
    )


def _check_heterogeneity(fit: ConjointResult, alpha: float) -> BiResult | None:
    h = fit.heterogeneity
    if h is None:
        return None
    p = h["p"]
    test = ("Do people differ in what they like?", "Apakah selera orang berbeda-beda?")
    checks = (
        "An F test (a Chow test; Chow, 1960) of whether one set of part-worths fits everyone, against one set "
        "per person.",
        "Uji F (uji Chow; Chow, 1960) apakah satu set part-worth cocok untuk semua orang, dibanding satu set per "
        "orang.",
    )
    pv = ("< 0.001", "< 0.001") if p < 0.001 else (f"= {p:.3f}", f"= {p:.3f}")
    if p < alpha:
        return bi_result(
            key="conjoint_heterogeneity",
            how_to_read=_HTR_CONJOINT_HETEROGENEITY,
            outcome="differ",
            test=test,
            checks=checks,
            verdict=(
                f"People differ clearly in their part-worths (F = {fmt(h['f'])}, p {pv[0]}, below {alpha:g}).",
                f"Part-worth antarorang jelas berbeda (F = {fmt(h['f'])}, p {pv[1]}, di bawah {alpha:g}).",
            ),
            meaning=(
                "The whole-sample part-worths are an average of different tastes and may describe nobody well. "
                "There may be segments: groups of people who want different things.",
                "Part-worth seluruh sampel adalah rata-rata dari selera yang berbeda dan mungkin tidak menggambarkan "
                "siapa pun dengan baik. Mungkin ada segmen: kelompok orang yang menginginkan hal berbeda.",
            ),
            next_step=(
                "Report importance averaged per person (not only aggregate), and look for segments by clustering "
                "fit.individual_partworths (for example with pm.kmeans).",
                "Laporkan kepentingan yang dirata-ratakan per orang (bukan hanya agregat), dan cari segmen dengan "
                "mengelompokkan fit.individual_partworths (misalnya dengan pm.kmeans).",
            ),
            problem=True,
            statistic=h["f"],
            p_value=p,
            alpha=alpha,
            statistic_name="F",
            details=dict(h),
        )
    return bi_result(
        key="conjoint_heterogeneity",
        how_to_read=_HTR_CONJOINT_HETEROGENEITY,
        outcome="similar",
        test=test,
        checks=checks,
        verdict=(
            f"No clear differences between people's part-worths (F = {fmt(h['f'])}, p {pv[0]}, not below {alpha:g}).",
            f"Tidak ada perbedaan jelas antara part-worth tiap orang (F = {fmt(h['f'])}, p {pv[1]}, tidak di bawah "
            f"{alpha:g}).",
        ),
        meaning=(
            "One set of part-worths for the whole sample describes people reasonably well.",
            "Satu set part-worth untuk seluruh sampel cukup baik menggambarkan responden.",
        ),
        next_step=("The whole-sample results can be reported.", "Hasil seluruh sampel dapat dilaporkan."),
        problem=False,
        statistic=h["f"],
        p_value=p,
        alpha=alpha,
        statistic_name="F",
        details=dict(h),
    )


def _check_holdout(fit: ConjointResult) -> BiResult | None:
    h = fit.holdout_stats
    if h is None:
        return None
    tau = h["kendall"]
    test = ("Holdout validation", "Validasi holdout")
    checks = (
        "Whether the model predicts ratings of profiles it did not see (holdouts).",
        "Apakah model dapat memprediksi nilai profil yang tidak dipakai dalam estimasi (holdout).",
    )
    if not np.isfinite(tau):
        return bi_result(
            key="conjoint_holdout",
            how_to_read=_HTR_CONJOINT_HOLDOUT,
            outcome="too_few",
            test=test,
            checks=checks,
            verdict=(
                "There are too few distinct holdout profiles (3 or more are needed) to judge the predictions.",
                "Profil holdout yang berbeda terlalu sedikit (perlu 3 atau lebih) untuk menilai prediksi.",
            ),
            meaning=("The predictive validity is unknown.", "Validitas prediktif belum diketahui."),
            next_step=("Use at least 3 holdout profiles.", "Gunakan sedikitnya 3 profil holdout."),
            problem=None,
            details=dict(h),
        )
    good = tau > 0 and h["kendall_p"] < 0.05 if np.isfinite(h["kendall_p"]) else tau > 0
    return bi_result(
        key="conjoint_holdout",
        how_to_read=_HTR_CONJOINT_HOLDOUT,
        outcome="good" if good else "weak",
        test=test,
        checks=checks,
        verdict=(
            f"On the holdout profiles, the predicted order agrees with the observed order at Kendall tau = "
            f"{fmt(tau, 3)} (p = {R.pvalue_text(h['kendall_p'])}).",
            f"Pada profil holdout, urutan prediksi sejalan dengan urutan pengamatan sebesar Kendall tau = "
            f"{fmt(tau, 3)} (p = {R.pvalue_text(h['kendall_p'])}).",
        ),
        meaning=(
            "The model predicts new profiles well, a sign of predictive validity (Hair et al., 2019)."
            if good
            else "The model predicts new profiles poorly, so its part-worths may not carry over to other products.",
            "Model memprediksi profil baru dengan baik, tanda validitas prediktif (Hair dkk., 2019)."
            if good
            else "Model kurang mampu memprediksi profil baru, jadi part-worth-nya mungkin tidak berlaku untuk produk "
            "lain.",
        ),
        next_step=(
            "No action needed."
            if good
            else "Check the fit of each person and the design; consider more profiles.",
            "Tidak perlu tindakan."
            if good
            else "Periksa kecocokan tiap orang dan desainnya; pertimbangkan menambah profil.",
        ),
        problem=not good,
        statistic=tau,
        p_value=h["kendall_p"],
        statistic_name="Kendall tau",
        details=dict(h),
    )


def _rating_checks(fit: ConjointResult, alpha: float) -> list[BiResult]:
    c = fit.coder
    out: list[BiResult] = [_check_df(fit)]
    for chk in (_check_fit(fit), _check_heterogeneity(fit, alpha)):
        if chk is not None:
            out.append(chk)
    if fit.ordered:
        ind = None
        if fit.individual_partworths is not None:
            ind = fit.individual_partworths.drop(columns="constant").to_numpy()
        out.append(
            R.check_reversals(
                c,
                fit.ordered,
                fit.partworths.part_worth.to_numpy(),
                "conjoint",
                individual=ind,
                respondents=list(fit.individual_partworths.index)
                if fit.individual_partworths is not None
                else None,
            )
        )
    assert fit._data is not None and fit._X is not None  # noqa: S101
    profiles = fit._data.drop_duplicates(subset=fit.attributes)
    Xp = c.encode(profiles)
    out.append(R.check_balance(c, profiles, Xp, "conjoint", ("profiles", "profil")))
    use = "average" if fit.individual_importance is not None else "aggregate"
    imp = fit.importance[use]
    lev = R.check_levels_effect(c, imp, "conjoint")
    if lev is not None:
        out.append(lev)
    out.append(R.check_dominance(imp, "conjoint"))
    hold = _check_holdout(fit)
    if hold is not None:
        out.append(hold)
    return out


# ---------------------------------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------------------------------


def conjoint(
    data: pd.DataFrame,
    response: str,
    attributes: list[str],
    *,
    respondent: str | None = None,
    coding: str = "effects",
    levels: dict[str, list[Any]] | None = None,
    ordered: dict[str, str] | None = None,
    holdout: str | None = None,
    response_type: str = "rating",
    robust: bool = False,
    alpha: float = 0.05,
) -> ConjointResult:
    """Rating- or ranking-based (traditional, full-profile) conjoint analysis.

    Parameters
    ----------
    data : DataFrame
        Long form: one row per person and profile, with a column per attribute and the rating.
    response : str
        The rating (higher = more liked) or rank (1 = best; set ``response_type="rank"``).
    attributes : list of str
        The attribute columns. Each distinct value is a level.
    respondent : str, optional
        Column that identifies the person. With it, part-worths and importance are also worked out for each
        person (one regression per person, as R's ``conjoint::caPartUtilities``).
    coding : {"effects", "dummy"}, default "effects"
        ``"effects"``: the part-worths of each attribute add up to zero (as R's conjoint package).
        ``"dummy"``: the first level of each attribute is the zero baseline.
    levels : dict, optional
        The order of the levels of some attributes, e.g. ``{"price": ["low", "medium", "high"]}``. Otherwise
        categories keep their order, numbers are sorted and text keeps the order it first appears in.
    ordered : dict, optional
        Attributes whose utility should rise or fall along the levels, e.g. ``{"price": "decreasing"}``;
        checks for reversed (illogical) part-worths.
    holdout : str, optional
        A True/False column marking holdout ratings: left out of estimation and used to test the predictions.
    response_type : {"rating", "rank"}, default "rating"
        Ranks are turned into scores: score = number of profiles of the person + 1 - rank.
    robust : bool, default False
        Use cluster-robust standard errors (clustered by respondent, CR1 as R's ``sandwich::vcovCL``) for the
        whole-sample confidence intervals and p-values. They are always reported in ``se_robust`` when
        ``respondent`` is given; the default intervals use ordinary least-squares errors, as R's ``lm()`` and
        the conjoint package do.
    alpha : float, default 0.05
        Significance level for tests and confidence intervals.

    Returns
    -------
    ConjointResult

    Raises
    ------
    KeyError
        A named column is missing (the message lists the columns that exist).
    ValueError
        Missing or non-numeric ratings, an attribute with one level, a design that cannot be estimated, or a
        bad option.
    """
    alpha = check_alpha(alpha)
    check_coding(coding)
    if response_type not in RESPONSE_TYPES:
        raise ValueError(f"response_type must be 'rating' or 'rank'; got {response_type!r}.")
    if isinstance(attributes, str):
        attributes = [attributes]
    attributes = list(attributes)
    if not attributes:
        raise ValueError("Give at least one attribute column in attributes=.")
    if response in attributes:
        raise ValueError(f"{response!r} is both the response and an attribute; it can only be one.")
    needed = [response, *attributes] + [c for c in (respondent, holdout) if c]
    check_frame(data, needed)
    df = data.copy()
    if not pd.api.types.is_numeric_dtype(df[response]):
        raise ValueError(
            f"The response {response!r} must be numbers (ratings or ranks); it holds {df[response].dtype}."
        )
    if df[response].isna().any():
        raise ValueError(
            f"The response {response!r} has {int(df[response].isna().sum())} missing value(s). Drop those rows first."
        )
    if respondent is not None and df[respondent].isna().any():
        raise ValueError(f"The respondent column {respondent!r} has missing values.")
    if response_type == "rank":
        if respondent is None:
            n_prof = float(len(df))
            df[response] = n_prof + 1 - df[response]
        else:
            n_each = df.groupby(respondent)[response].transform("size")
            df[response] = n_each + 1 - df[response]
    hold_mask = np.zeros(len(df), dtype=bool)
    if holdout is not None:
        if df[holdout].isna().any() or not set(pd.unique(df[holdout])) <= {True, False}:
            raise ValueError(f"The holdout column {holdout!r} must hold only True/False (or 1/0).")
        hold_mask = df[holdout].astype(bool).to_numpy()
        if hold_mask.all():
            raise ValueError("Every row is marked as holdout; at least some rows are needed for estimation.")
    est = df.loc[~hold_mask].reset_index(drop=True)
    hold = df.loc[hold_mask].reset_index(drop=True)
    coder = Coder.build(est, attributes, coding, levels)
    ordered_ = R.check_ordered(ordered, coder)
    X = np.column_stack([np.ones(len(est)), coder.encode(est)])
    y = est[response].to_numpy(dtype=float)
    k = X.shape[1]
    pooled = ols(X, y)
    if pooled.rank < k:
        raise ValueError(
            "The part-worths cannot be estimated: the profiles do not separate the attributes (some levels always "
            "appear together, or there are fewer distinct profiles than values to estimate). Check the design, "
            "for example with pm.conjoint_design()."
        )
    if robust and respondent is None:
        raise ValueError("robust=True clusters standard errors by respondent; also pass respondent=.")
    z = float(stats.norm.ppf(1 - alpha / 2))
    tcrit = float(stats.t.ppf(1 - alpha / 2, pooled.df_resid)) if pooled.df_resid > 0 else float("nan")
    se_ols = np.sqrt(np.diag(pooled.cov))
    cov_rob = None
    if respondent is not None and est[respondent].nunique() > 1 and pooled.df_resid > 0:
        cov_rob = _cluster_cov(X, pooled.resid, est[respondent].to_numpy())
    cov_use = cov_rob if (robust and cov_rob is not None) else pooled.cov
    se = np.sqrt(np.diag(cov_use))
    names = ["constant", *coder.columns]
    tvals = pooled.coef / se
    pvals = 2 * stats.t.sf(np.abs(tvals), pooled.df_resid) if pooled.df_resid > 0 else np.full(k, np.nan)
    coefs = pd.DataFrame(
        {
            "coef": pooled.coef,
            "se": se_ols,
            **({"se_robust": np.sqrt(np.diag(cov_rob))} if cov_rob is not None else {}),
            "t": tvals,
            "p": pvals,
            "ci_low": pooled.coef - tcrit * se,
            "ci_high": pooled.coef + tcrit * se,
        },
        index=names,
    )
    cov_b = cov_use[1:, 1:]
    pw = R.partworth_table(
        coder, pooled.coef[1:], cov_b, tcrit if np.isfinite(tcrit) else z, coding == "dummy"
    )
    agg_imp = importance(coder, pw.part_worth.to_numpy())[0]

    # -- one regression per person ------------------------------------------------------------------
    ind_params = None
    ind_ids: list[Any] = []
    ind_pw = None
    ind_imp = None
    rf = None
    het = None
    poor: list[Any] = []
    if respondent is not None:
        groups = est.groupby(respondent, sort=True).indices
        ind_ids = list(groups)
        n_per = float(np.median([len(v) for v in groups.values()]))
        all_ok = True
        params = np.zeros((len(ind_ids), k))
        rows = []
        rss_sep = 0.0
        df_sep = 0
        for i, rid in enumerate(ind_ids):
            idx = groups[rid]
            Xi, yi = X[idx], y[idx]
            fi = ols(Xi, yi, with_cov=False)
            if fi.rank < k:
                all_ok = False
                break
            params[i] = fi.coef
            flat = bool(np.ptp(yi) == 0)
            r, _, tau, _ = _corr(yi, fi.fitted)
            rss_sep += fi.rss
            df_sep += fi.df_resid
            adj = fi.adj_r2
            rows.append(
                {
                    "respondent": rid,
                    "n": len(idx),
                    "df": fi.df_resid,
                    "r2": fi.r2,
                    "adj_r2": adj,
                    "pearson": r,
                    "kendall": tau,
                    "straight_liner": flat,
                    "poor": flat or (fi.df_resid > 0 and np.isfinite(adj) and adj <= 0),
                }
            )
        if all_ok:
            ind_params = params
            pw_ind = coder.partworths(params[:, 1:].T).T
            cols = ["constant"] + [f"{a}: {v}" for a, v in coder.level_index]
            ind_pw = pd.DataFrame(np.column_stack([params[:, 0], pw_ind]), index=ind_ids, columns=cols)
            ind_pw.index.name = respondent
            ind_imp = pd.DataFrame(importance(coder, pw_ind), index=ind_ids, columns=attributes)
            ind_imp.index.name = respondent
            rf = pd.DataFrame(rows).set_index("respondent")
            rf.index.name = respondent
            poor = rf.index[rf.poor].tolist()
            # Chow-type F test: constant per person + common part-worths, against one regression per person
            if df_sep > 0 and len(ind_ids) > 1:
                D = pd.get_dummies(est[respondent]).to_numpy(dtype=float)
                Xr = np.column_stack([D, X[:, 1:]])
                fr = ols(Xr, y, with_cov=False)
                df_r = fr.df_resid
                if df_r > df_sep and rss_sep > 0:
                    f = ((fr.rss - rss_sep) / (df_r - df_sep)) / (rss_sep / df_sep)
                    het = {
                        "f": float(f),
                        "df1": float(df_r - df_sep),
                        "df2": float(df_sep),
                        "p": float(stats.f.sf(f, df_r - df_sep, df_sep)),
                        "rss_common": fr.rss,
                        "rss_individual": rss_sep,
                    }
    else:
        n_per = float(len(est))

    # -- importance table --------------------------------------------------------------------------
    imp = pd.DataFrame(index=pd.Index(attributes, name="attribute"))
    if ind_imp is not None:
        imp["average"] = ind_imp.mean(axis=0, skipna=True).to_numpy()
    imp["aggregate"] = agg_imp

    # -- fit statistics -------------------------------------------------------------------------------
    df_model = k - 1
    f_stat = ((pooled.tss - pooled.rss) / df_model) / pooled.sigma2 if pooled.df_resid > 0 else float("nan")
    f_p = float(stats.f.sf(f_stat, df_model, pooled.df_resid)) if np.isfinite(f_stat) else float("nan")
    prof = est.groupby(attributes, sort=False)[response].mean().reset_index()
    pred = np.column_stack([np.ones(len(prof)), coder.encode(prof)]) @ pooled.coef
    pr, prp, kt, ktp = _corr(prof[response].to_numpy(dtype=float), pred)
    fit_stats = {
        "r2": pooled.r2,
        "adj_r2": pooled.adj_r2,
        "f": float(f_stat),
        "f_p": f_p,
        "df_model": float(df_model),
        "df_resid": float(pooled.df_resid),
        "pearson": pr,
        "pearson_p": prp,
        "kendall": kt,
        "kendall_p": ktp,
        "n_profiles": float(len(prof)),
        "mean_individual_r2": float(rf.r2.mean()) if rf is not None else float("nan"),
    }

    # -- holdout --------------------------------------------------------------------------------------
    hstats = None
    if len(hold):
        Xh = np.column_stack([np.ones(len(hold)), coder.encode(hold, "holdout rows")])
        yh = hold[response].to_numpy(dtype=float)
        hp = hold.groupby(attributes, sort=False)[response].mean().reset_index()
        hpred = np.column_stack([np.ones(len(hp)), coder.encode(hp)]) @ pooled.coef
        hr_, hrp_, ht_, htp_ = _corr(hp[response].to_numpy(dtype=float), hpred)
        hstats = {
            "n_rows": float(len(hold)),
            "pearson": hr_,
            "pearson_p": hrp_,
            "kendall": ht_,
            "kendall_p": htp_,
        }
        if ind_params is not None:
            assert respondent is not None  # noqa: S101
            pos = {r: i for i, r in enumerate(ind_ids)}
            prs, kts, hits = [], [], []
            for rid, idx in hold.groupby(respondent).indices.items():
                if rid not in pos:
                    continue
                ph = Xh[idx] @ ind_params[pos[rid]]
                oh = yh[idx]
                r_, _, t_, _ = _corr(oh, ph)
                prs.append(r_)
                kts.append(t_)
                if len(idx) >= 2:
                    hits.append(_hit(oh, ph))
            hstats["mean_pearson"] = float(np.nanmean(prs)) if np.isfinite(prs).any() else float("nan")
            hstats["mean_kendall"] = float(np.nanmean(kts)) if np.isfinite(kts).any() else float("nan")
            hstats["hit_rate"] = float(np.mean(hits)) if hits else float("nan")

    # -- best and worst profile ------------------------------------------------------------------------
    ideal: dict[str, Any] = {}
    worst: dict[str, Any] = {}
    for a in attributes:
        sub = pw[pw.attribute == a]
        ideal[a] = sub.level.iloc[int(np.argmax(sub.part_worth.to_numpy()))]
        worst[a] = sub.level.iloc[int(np.argmin(sub.part_worth.to_numpy()))]
    const = float(pooled.coef[0])
    ideal_u = const + sum(float(pw[pw.attribute == a].part_worth.max()) for a in attributes)
    worst_u = const + sum(float(pw[pw.attribute == a].part_worth.min()) for a in attributes)

    return ConjointResult(
        response=response,
        attributes=attributes,
        respondent=respondent,
        coding=coding,
        response_type=response_type,
        levels=dict(coder.levels),
        n_obs=len(est),
        n_respondents=len(ind_ids) if respondent else 1,
        constant=const,
        coefficients=coefs,
        partworths=pw,
        individual_partworths=ind_pw,
        importance=imp,
        individual_importance=ind_imp,
        fit_stats=fit_stats,
        respondent_fit=rf,
        heterogeneity=het,
        holdout_stats=hstats,
        ideal_profile=ideal,
        worst_profile=worst,
        ideal_utility=ideal_u,
        worst_utility=worst_u,
        poor_fit=poor,
        alpha=alpha,
        ordered=ordered_,
        holdout=holdout,
        robust=bool(robust),
        _coder=coder,
        _pooled=pooled,
        _data=df if response_type == "rating" else df,
        _ind_params=ind_params,
        _ind_ids=ind_ids,
        _n_per_resp=n_per,
        _X=X,
    )


# ---------------------------------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------------------------------


@dataclass(repr=False)
class ConjointDesign(ReportMixin):
    """A set of product profiles from :func:`conjoint_design`.

    Attributes
    ----------
    profiles : DataFrame
        One row per profile (column ``profile`` numbers them from 1), with a level for every attribute.
    attributes : dict
        The attributes and their levels.
    kind : str
        ``"full factorial"`` or ``"fractional (D-efficient)"``.
    n_full : int
        Number of profiles in the full factorial.
    n_parameters : int
        Values a conjoint model estimates from these attributes (constant plus levels minus attributes).
    d_efficiency : float
        D-efficiency in percent (100 = orthogonal and balanced; Kuhfeld et al., 1994).
    balance : DataFrame
        How often each level appears.
    max_correlation : float
        Largest absolute correlation between the codings of two different attributes (0 = orthogonal).
    """

    profiles: pd.DataFrame
    attributes: dict[str, list[Any]]
    kind: str
    n_full: int
    n_parameters: int
    d_efficiency: float
    balance: pd.DataFrame
    max_correlation: float
    seed: int
    alpha: float = 0.05

    def __repr__(self) -> str:
        return f"<ConjointDesign: {len(self.profiles)} profiles, {self.kind}, D-efficiency {self.d_efficiency:.1f}%>"

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        n = len(self.profiles)
        p = self.n_parameters
        lines: list[Text | Any] = [
            (
                f"{n} profiles from {len(self.attributes)} attributes "
                f"({', '.join(f'{a} {len(v)} levels' for a, v in self.attributes.items())}); the full factorial has "
                f"{self.n_full}.",
                f"{n} profil dari {len(self.attributes)} atribut "
                f"({', '.join(f'{a} {len(v)} level' for a, v in self.attributes.items())}); desain faktorial penuh "
                f"berisi {self.n_full}.",
            ),
            (
                f"D-efficiency is {fmt(self.d_efficiency, 1)}%. It compares the design with an ideal orthogonal, "
                "balanced design of the same size (100%). Higher means part-worths are estimated more precisely "
                "(Kuhfeld et al., 1994).",
                f"D-efficiency sebesar {fmt(self.d_efficiency, 1)}%. Angka ini membandingkan desain dengan desain "
                "ideal yang ortogonal dan seimbang dengan ukuran yang sama (100%). Makin tinggi, makin tepat "
                "part-worth diestimasi (Kuhfeld dkk., 1994).",
            ),
            (
                f"The largest correlation between two attributes is {fmt(self.max_correlation, 3)} (0 means the "
                "attributes vary independently).",
                f"Korelasi terbesar antara dua atribut adalah {fmt(self.max_correlation, 3)} (0 berarti atribut "
                "berubah secara independen).",
            ),
            (
                f"A conjoint model of these attributes estimates {p} values, so each person needs at least {p} "
                f"profiles, and about {int(np.ceil(1.5 * p))} or more by the common 1.5-times rule (Orme, 2010).",
                f"Model konjoin untuk atribut ini mengestimasi {p} nilai, jadi setiap orang perlu sedikitnya {p} "
                f"profil, dan sekitar {int(np.ceil(1.5 * p))} atau lebih menurut aturan umum 1,5 kali (Orme, 2010).",
            ),
        ]
        if self.kind != "full factorial":
            lines.append(
                (
                    f"The fraction was chosen from the full factorial by Fedorov's exchange method (Fedorov, 1972) "
                    f"with seed {self.seed}, so the same call gives the same profiles.",
                    f"Fraksi dipilih dari desain faktorial penuh dengan metode pertukaran Fedorov (Fedorov, 1972) "
                    f"dengan seed {self.seed}, sehingga pemanggilan yang sama memberi profil yang sama.",
                )
            )
        secs = [
            Section(title=("The design", "Desain"), lines=lines),
            Section(title=("Profiles", "Profil"), lines=[], table=self.profiles.set_index("profile")),
            Section(
                title=("Level balance", "Keseimbangan level"),
                lines=[
                    (
                        "In a balanced design every level of an attribute appears equally often.",
                        "Pada desain seimbang, setiap level suatu atribut muncul sama seringnya.",
                    )
                ],
                table=self.balance.set_index(["attribute", "level"]),
                table_id_columns={"count": "jumlah", "share": "persen"},
                digits=1,
            ),
        ]
        results: list[BiResult] = []
        if checks:
            results.append(_design_check(self))
        return MethodReport(
            title="Checks for the conjoint design",
            title_id="Pemeriksaan desain konjoin",
            results=list(results),
            notes=[],
            method=("Conjoint design", "Desain konjoin"),
            about=(
                "A design lists the product profiles people will rate or choose from. A full factorial shows every "
                "combination of levels; a fraction shows a well-chosen subset, so the task stays short.",
                "Desain berisi daftar profil produk yang akan dinilai atau dipilih responden. Desain faktorial penuh "
                "memuat semua kombinasi level; desain fraksional memuat sebagian yang dipilih dengan baik, sehingga "
                "tugas responden tetap singkat.",
            ),
            sections=secs,
            tables={"profiles": self.profiles, "balance": self.balance},
            fitted=self,
        )


def _design_check(d: ConjointDesign) -> BiResult:
    n = len(d.profiles)
    p = d.n_parameters
    test = ("Quality of the design", "Kualitas desain")
    checks = (
        "Whether there are enough profiles and whether the design is efficient and balanced.",
        "Apakah jumlah profil cukup dan apakah desainnya efisien dan seimbang.",
    )
    details = {"d_efficiency": d.d_efficiency, "max_correlation": d.max_correlation, "n": n, "parameters": p}
    if n < 1.5 * p or d.d_efficiency < 80:
        few = n < 1.5 * p
        weak = d.d_efficiency < 80
        if few and weak:
            short = (
                "there are too few profiles and the design is not efficient",
                "profil terlalu sedikit dan desain kurang efisien",
            )
        elif few:
            short = (
                "there are too few profiles (the design itself is efficient)",
                "profil terlalu sedikit (desainnya sendiri efisien)",
            )
        else:
            short = ("the design is not efficient enough", "desain kurang efisien")
        return bi_result(
            key="conjoint_design",
            outcome="weak",
            test=test,
            checks=checks,
            verdict=(
                f"There are {n} profiles for {p} values. The design is {fmt(d.d_efficiency, 1)}% efficient "
                "(D-efficiency).",
                f"Ada {n} profil untuk {p} nilai. Efisiensi desainnya {fmt(d.d_efficiency, 1)}% (D-efficiency).",
            ),
            meaning=(
                "plainmetrics suggests at least 1.5 times as many profiles as values (Orme, 2010) and a D-efficiency "
                f"of 80% or more. Here {short[0]}, so each person's part-worths will be less precise.",
                "plainmetrics menyarankan sedikitnya 1,5 kali lebih banyak profil daripada nilai (Orme, 2010) dan "
                f"D-efficiency 80% atau lebih. Di sini {short[1]}, sehingga part-worth tiap orang kurang tepat.",
            ),
            next_step=(
                f"Ask for more profiles, e.g. pm.conjoint_design(attributes, n_profiles={int(np.ceil(1.5 * p))}), "
                "or use fewer levels.",
                f"Minta lebih banyak profil, misalnya pm.conjoint_design(attributes, n_profiles={int(np.ceil(1.5 * p))}), "
                "atau kurangi level.",
            ),
            problem=True,
            statistic=d.d_efficiency,
            statistic_name="D-efficiency (%)",
            details=details,
        )
    return bi_result(
        key="conjoint_design",
        outcome="good",
        test=test,
        checks=checks,
        verdict=(
            f"There are {n} profiles for {p} values. The design is {fmt(d.d_efficiency, 1)}% efficient "
            "(D-efficiency).",
            f"Ada {n} profil untuk {p} nilai. Efisiensi desainnya {fmt(d.d_efficiency, 1)}% (D-efficiency).",
        ),
        meaning=(
            "Enough profiles (at least 1.5 times the values; Orme, 2010) and an efficient design (80% or more).",
            "Profil cukup (sedikitnya 1,5 kali jumlah nilai; Orme, 2010) dan desainnya efisien (80% atau lebih).",
        ),
        next_step=(
            "Shuffle the order of the profiles for each person when you run the survey.",
            "Acak urutan profil untuk setiap responden saat survei dijalankan.",
        ),
        problem=False,
        statistic=d.d_efficiency,
        statistic_name="D-efficiency (%)",
        details=details,
    )


def conjoint_design(
    attributes: dict[str, list[Any]],
    n_profiles: int | None = None,
    *,
    seed: int = 0,
    n_starts: int = 20,
) -> ConjointDesign:
    """Build conjoint profiles: the full factorial, or a D-efficient fraction of it.

    Parameters
    ----------
    attributes : dict
        Attribute name -> list of its levels, e.g. ``{"price": ["low", "mid", "high"], "brand": ["A", "B"]}``.
    n_profiles : int, optional
        Number of profiles. ``None`` gives the full factorial. Otherwise a fraction is chosen from the full
        factorial by Fedorov exchange to maximise D-efficiency (for 3^4 in 9 profiles this finds an
        orthogonal array like the L9, 100% efficient).
    seed : int, default 0
        Random seed of the search, so results repeat.
    n_starts : int, default 20
        Number of random starts of the search.

    Returns
    -------
    ConjointDesign
    """
    if not isinstance(attributes, dict) or not attributes:
        raise TypeError(
            "attributes must be a dict of attribute name -> list of levels, e.g. {'price': [1, 2, 3]}."
        )
    attrs: dict[str, list[Any]] = {}
    for a, lv in attributes.items():
        lv = list(lv)
        if len(lv) < 2:
            raise ValueError(f"Attribute {a!r} needs at least 2 levels; it has {len(lv)}.")
        if len(set(map(str, lv))) != len(lv):
            raise ValueError(f"Attribute {a!r} lists the same level twice: {lv}.")
        attrs[a] = lv
    n_levels = [len(v) for v in attrs.values()]
    n_full = int(np.prod(n_levels))
    p = 1 + sum(k - 1 for k in n_levels)
    if n_full > 100_000:
        raise ValueError(
            f"The full factorial has {n_full:,} profiles, too many to search. Use fewer attributes or levels."
        )
    cand = np.array(list(itertools.product(*[range(k) for k in n_levels])), dtype=int)
    if n_profiles is None or n_profiles == n_full:
        codes = cand
        kind = "full factorial"
    else:
        if not isinstance(n_profiles, (int, np.integer)) or n_profiles < p:
            raise ValueError(
                f"n_profiles must be a whole number of at least {p} (the number of values to estimate: a constant "
                f"plus levels minus attributes); got {n_profiles!r}."
            )
        if n_profiles > n_full:
            raise ValueError(f"n_profiles ({n_profiles}) is more than the full factorial ({n_full}).")
        if n_starts < 1:
            raise ValueError("n_starts must be at least 1.")
        idx = fedorov(cand, n_levels, int(n_profiles), seed=seed, n_starts=n_starts)
        codes = cand[idx]
        kind = "fractional (D-efficient)"
    names = list(attrs)
    prof = pd.DataFrame({a: [attrs[a][c] for c in codes[:, j]] for j, a in enumerate(names)})
    prof.insert(0, "profile", np.arange(1, len(prof) + 1))
    deff = d_efficiency(codes, n_levels)
    coder = Coder.build(prof, names, "effects", attrs)
    X = coder.encode(prof)
    r, _ = R.max_abs_corr(coder, X)
    bal = R.balance_table(coder, prof)
    return ConjointDesign(
        profiles=prof,
        attributes=attrs,
        kind=kind,
        n_full=n_full,
        n_parameters=p,
        d_efficiency=deff,
        balance=bal,
        max_correlation=r,
        seed=seed,
    )


# ---------------------------------------------------------------------------------------------------
# Advice
# ---------------------------------------------------------------------------------------------------

from ._conjoint_advice import KEYS as _ADVICE_KEYS  # noqa: E402
from ._conjoint_advice import advise_conjoint as _advise  # noqa: E402

register_advice(FAMILY, _ADVICE_KEYS, _advise)
